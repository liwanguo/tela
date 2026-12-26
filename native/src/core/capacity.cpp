#include "core/capacity.h"

#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/os/nvml.h"
#include "core/parse.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct RamBudgetState {
  struct Entry { std::uint64_t id = 0; std::optional<std::size_t> value; };
  std::mutex mu;
  std::uint64_t next_id = 0;
  std::vector<Entry> stack{Entry{}};
};
RamBudgetState& ram_budget_state() noexcept { static RamBudgetState state; return state; }

}  // namespace

namespace tela::cuda {
namespace {

using namespace admission;
constexpr Resource k_ram{ResourceKind::ram}, k_commit{ResourceKind::commit}, k_cgroup{ResourceKind::cgroup},
    k_pin{ResourceKind::pin}, k_disk{ResourceKind::disk};
constexpr std::array k_host_scopes{k_ram, k_commit, k_pin, k_cgroup};

int resolve_dev(int device, int fallback = -1) noexcept {
  if (device >= 0) return device;
  if (!os::has_cuda_driver()) return fallback;
  int dev = fallback;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return fallback; }
  return dev;
}
int dev_attr(int dev, cudaDeviceAttr attr) noexcept {
  int val = 0;
  if (dev < 0 || cudaDeviceGetAttribute(&val, attr, dev) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  return val;
}
bool nvml_ok(os::NvmlReturn s) {
  if (s == os::k_nvml_success) return true;
  if (s == os::k_nvml_err_not_supported || s == os::k_nvml_err_no_permission || os::is_nvml_tdr_fault(s)) return false;
  throw std::runtime_error("NVML query failed with status " + std::to_string(int(s)));
}
os::NvmlDevice lookup_nvml(const os::NvmlClient& nvml, int device) {
  if (!nvml.has_device_by_pci()) return nullptr;
  char pci[64]{};
  CUDA_CHECK(cudaDeviceGetPCIBusId(pci, static_cast<int>(sizeof(pci)), device));
  os::NvmlDevice handle = nullptr;
  return nvml_ok(nvml.device_by_pci(pci, &handle)) ? handle : nullptr;
}
DeviceVramInfo query_vram_locked(int device) {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (device < 0 || device >= count) throw std::invalid_argument("invalid CUDA device ordinal " + std::to_string(device));
  gpu::DeviceGuard guard(device);
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  if (!total_b || free_b > total_b) throw std::runtime_error("invalid CUDA memory reading");
  return {free_b, total_b};
}
std::size_t free_device_bytes(int device) { const auto i = query_vram_locked(device); return std::min(i.free_bytes, nvml_free_bytes(device).value_or(i.free_bytes)); }
std::size_t query_disk_free_bytes(const std::filesystem::path& dir) noexcept {
  std::error_code ec;
  std::filesystem::path cur = dir.empty() ? parse::default_spill_dir() : dir;
  while (!cur.empty() && !std::filesystem::exists(cur, ec) && cur.parent_path() != cur) cur = cur.parent_path();
  const auto sp = std::filesystem::space(cur.empty() ? std::filesystem::path(".") : cur, ec);
  constexpr auto k_cap = static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max() / 2);
  return ec ? static_cast<std::size_t>(k_cap) : static_cast<std::size_t>(std::min(sp.available, k_cap));
}
std::vector<Limit> discover_resource(Resource r) {
  if (r.kind != ResourceKind::device && r.kind != ResourceKind::process) throw std::invalid_argument("missing memory resource");
  int integrated = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, r.id));
  const std::size_t free_b = free_device_bytes(r.id);
  const Reading proc = observe_process_reading(free_b, process_usage_bytes(r.id));
  return {{{ResourceKind::device, r.id}, Account{.free_bytes = free_b}, true, integrated != 0},
          {{ResourceKind::process, r.id}, Account{.free_bytes = proc.free_bytes, .observed_used_bytes = proc.used_bytes}, true, false}};
}
std::optional<Reading> observe_host(const Limit& lim, const os::HostCapacity& host) {
  const auto& mem = host.memory;
  if (!mem.total_bytes || lim.resource.id != 0) return {};
  const auto owned = lim.account.owned_bytes, rem = vram::sat_sub(mem.total_bytes, owned);
  switch (lim.resource.kind) {
    case ResourceKind::ram:
      return Reading{.free_bytes = std::min(mem.available_bytes, rem), .cap_bytes = mem.total_bytes};
    case ResourceKind::commit: return Reading{.free_bytes = mem.commit_available_bytes};
    case ResourceKind::cgroup:
      return host.cgroup_available_bytes ? std::optional<Reading>(Reading{.free_bytes = *host.cgroup_available_bytes}) : std::nullopt;
    case ResourceKind::pin:
      return Reading{.free_bytes = std::min(vram::sat_sub(host.pin_limit_bytes, owned), rem), .cap_bytes = host.pin_limit_bytes};
    case ResourceKind::disk: return Reading{.free_bytes = lim.account.free_bytes};
    default: return {};
  }
}
bool retry_host_exhausted(const Exhausted& e, bool only_win_ram) {
  if (e.shortfall.is_ownership() || (only_win_ram && (!os::k_is_windows || e.resource != k_ram))) return false;
  if (os::k_is_windows && e.resource == k_ram) os::trim_working_set(std::size_t(256) << 20);
  refresh_host_memory();
  return true;
}
template <class OnExhausted>
Ledger::Grant reserve_retry(Ledger& ledger, std::span<const Amount> req, OnExhausted&& on_exhausted) {
  try { return ledger.reserve(req); }
  catch (const Exhausted& e) { if (!on_exhausted(e)) throw; return ledger.reserve(req); }
}

}  // namespace

DeviceVramInfo device_vram_info(int device) { if (!os::has_cuda_driver()) throw std::runtime_error("no CUDA driver"); if (device == -1) CUDA_CHECK(cudaGetDevice(&device)); return query_vram_locked(device); }
std::optional<DeviceVramInfo> try_device_vram_info(int device) noexcept { if (!os::has_cuda_driver()) return {}; try { return device_vram_info(device); } catch (...) { (void)cudaGetLastError(); return {}; } }
std::optional<std::size_t> nvml_free_bytes(int device) {
  const os::NvmlClient& nvml = os::NvmlClient::instance();
  if (!nvml.has_memory_info()) return {};
  const os::NvmlDevice h = lookup_nvml(nvml, device);
  os::NvmlMemory info{};
  if (!h || !nvml_ok(nvml.memory_info(h, &info))) return {};
  if (!info.total || info.free > info.total) throw std::runtime_error("invalid NVML memory reading");
  return checked::narrow<std::size_t>(info.free);
}
std::optional<std::size_t> process_usage_bytes(int device) {
  const os::NvmlClient& nvml = os::NvmlClient::instance();
  if (!nvml.has_compute_running_processes() && !nvml.has_graphics_running_processes()) return {};
  const os::NvmlDevice h = lookup_nvml(nvml, device);
  return h ? nvml.process_usage_bytes(h, os::process_id()) : std::nullopt;
}
std::size_t self_used_bytes(int device) noexcept {
  if (!os::has_cuda_driver()) return 0;
  const int dev = resolve_dev(device, -1);
  if (dev < 0) return 0;
  const auto info = try_device_vram_info(dev);
  try { if (const auto u = process_usage_bytes(dev); u && *u > 0 && (!info || *u <= info->total_bytes)) return *u; } catch (...) {}
  return info ? vram::sat_sub(info->total_bytes, info->free_bytes) : 0;
}
bool is_unified_memory(int device) noexcept { return os::has_cuda_driver() && dev_attr(resolve_dev(device, 0), cudaDevAttrIntegrated) != 0; }
bool is_wddm_device(int device) noexcept {
  if (!os::has_cuda_driver()) return false;
  const int dev = resolve_dev(device, 0);
  return dev >= 0 && dev_attr(dev, cudaDevAttrIntegrated) == 0 && (os::is_wsl() || (os::k_is_windows && dev_attr(dev, cudaDevAttrTccDriver) == 0));
}
os::HostBudget probe_host_budget(int device) noexcept {
  std::optional<std::size_t> dxgi;
  if (os::k_is_windows && os::has_cuda_driver()) {
    const int dev = resolve_dev(device, 0);
    cudaDeviceProp prop{};
    if (dev >= 0 && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.luidDeviceNodeMask != 0) {
      std::array<char, 8> luid{};
      std::memcpy(luid.data(), prop.luid, luid.size());
      dxgi = os::windows_dxgi_non_local_budget_bytes(luid, prop.luidDeviceNodeMask);
    } else if (dev >= 0) (void)cudaGetLastError();
  }
  return os::probe_host_budget(!is_unified_memory(device), dxgi);
}
std::optional<Reading> observe_memory(const Limit& lim) {
  if (lim.resource.kind == ResourceKind::device) return Reading{.free_bytes = free_device_bytes(lim.resource.id)};
  if (lim.resource.kind == ResourceKind::process)
    return observe_process_reading(free_device_bytes(lim.resource.id), process_usage_bytes(lim.resource.id));
  return observe_host(lim, os::host_capacity());
}
namespace {
struct LedgerHolder { Ledger ledger; std::mutex sync_mu; std::size_t active_cap = 0; Ledger::Budget active_budget; };
LedgerHolder& ledger_holder() {
  static LedgerHolder holder{Ledger([] {
    const os::HostCapacity host = os::host_capacity();
    std::vector<Limit> limits;
    for (Resource s : k_host_scopes) {
      if (s == k_cgroup && !host.cgroup_available_bytes) continue;
      Limit lim{s, {}};
      if (const auto r = observe_host(lim, host)) { lim.account.free_bytes = r->free_bytes; lim.account.cap_bytes = r->cap_bytes; }
      else lim.is_resolved = false;
      limits.push_back(lim);
    }
    limits.push_back(Limit{k_disk, Account{.free_bytes = query_disk_free_bytes({})}, true, false});
    return limits;
  }(), discover_resource), {}, 0, {}};
  return holder;
}
void sync_ram_budget_locked(LedgerHolder& h) noexcept {
  std::lock_guard sync_lock(h.sync_mu);
  const std::size_t want = os::host_ram_budget_bytes();
  if (want == h.active_cap) return;
  Ledger::Budget next;
  if (want > 0) { try { next = Ledger::Budget(h.ledger, {{k_ram, 0, want}, {k_commit, 0, want}}); } catch (...) { return; } }
  h.active_cap = want;
  std::swap(h.active_budget, next);
}
}  // namespace

void sync_ram_budget_state() noexcept { sync_ram_budget_locked(ledger_holder()); }
Ledger& memory_ledger() { auto& h = ledger_holder(); static const bool synced = (sync_ram_budget_locked(h), true); (void)synced; return h.ledger; }
std::size_t refresh_host_memory() {
  auto& h = ledger_holder();
  const auto scopes = std::span(k_host_scopes).first(k_host_scopes.size() - !h.ledger.inspect(k_cgroup).has_value());
  std::optional<os::HostCapacity> host;
  h.ledger.refresh([&](const Limit& l) { if (!host) host = os::host_capacity(); return observe_host(l, *host); }, false, scopes);
  sync_ram_budget_locked(h);
  return host ? host->pin_headroom_bytes : os::host_capacity().pin_headroom_bytes;
}
void refresh_disk_memory(const std::filesystem::path& dir) {
  memory_ledger().refresh([b = query_disk_free_bytes(dir)](const Limit&) { return Reading{.free_bytes = b}; }, false, std::span(&k_disk, 1));
}
std::size_t available_vram_bytes(int device, std::size_t floor_bytes, std::size_t cap_bytes,
                                 std::size_t owned_bytes, std::size_t fixed_bytes) {
  if (!os::has_cuda_driver()) throw std::runtime_error("no CUDA driver");
  if (device == -1) CUDA_CHECK(cudaGetDevice(&device));
  auto& ledger = memory_ledger();
  const Resource target{ResourceKind::device, device}, proc{ResourceKind::process, device};
  if (!ledger.ensure(target)) ledger.refresh(observe_memory, false, std::array{target, proc});
  const Account dev_acc = ledger.inspect(target)->account, proc_acc = ledger.inspect(proc)->account;
  const std::size_t eff_floor = std::max(dev_acc.floor_bytes, floor_bytes);
  std::size_t other_owned = vram::sat_sub(std::max(proc_acc.owned_bytes, proc_acc.observed_used_bytes), owned_bytes);
  const std::size_t eff_cap = proc_acc.cap_bytes ? (cap_bytes ? std::min(cap_bytes, *proc_acc.cap_bytes) : *proc_acc.cap_bytes) : cap_bytes;
  if (eff_cap > 0) other_owned = std::max(other_owned, std::min(eff_floor, eff_cap));
  return vram::usable_with_floor(vram::sat_add(dev_acc.free_bytes, owned_bytes), eff_floor, eff_cap, fixed_bytes, other_owned);
}
Ledger::Grant reserve_device_vram(int device, std::size_t bytes) {
  auto& ledger = memory_ledger();
  const std::array req{Amount{{ResourceKind::device, device}, bytes}};
  return reserve_retry(ledger, req, [&](const Exhausted&) {
    ledger.refresh(observe_memory, false, std::array{Resource{ResourceKind::device, device}, Resource{ResourceKind::process, device}});
    return true;
  });
}
Ledger::Grant reserve_host_ram(std::size_t bytes) {
  auto& h = ledger_holder();
  sync_ram_budget_locked(h);
  std::array<Amount, 3> reqs{{{k_ram, bytes}, {k_commit, bytes}}};
  const auto span = std::span(reqs).first(h.ledger.inspect(k_cgroup) ? (reqs[2] = {k_cgroup, bytes}, 3) : 2);
  return reserve_retry(h.ledger, span, [](const Exhausted& e) { return retry_host_exhausted(e, false); });
}
Ledger::Grant reserve_host_pin(std::size_t span_bytes, std::size_t headroom_bytes) {
  auto& ledger = memory_ledger();
  const std::size_t floor = std::max(headroom_bytes, refresh_host_memory()), budget = os::host_ram_budget_bytes();
  const std::optional<std::size_t> cap_eff = budget > 0 ? std::optional<std::size_t>(vram::sat_sub(budget, floor)) : std::nullopt;
  std::vector<Ledger::Ceiling> ceilings{{k_ram, floor, cap_eff}, {k_commit, floor, cap_eff}};
  std::array<Amount, 4> reqs{{{k_ram, 0}, {k_commit, 0}, {k_pin, span_bytes}}};
  std::size_t n = 3;
  if (ledger.inspect(k_cgroup)) { ceilings.push_back({k_cgroup, floor, {}}); reqs[2] = {k_cgroup, 0}; reqs[3] = {k_pin, span_bytes}; n = 4; }
  const Ledger::Budget guard(ledger, std::move(ceilings));
  return reserve_retry(ledger, std::span(reqs).first(n), [](const Exhausted& e) { return retry_host_exhausted(e, true); });
}
Ledger::Grant reserve_disk(const std::filesystem::path& dir, std::size_t bytes) {
  return reserve_retry(memory_ledger(), std::array{Amount{k_disk, bytes}}, [&](const Exhausted&) { refresh_disk_memory(dir); return true; });
}

}  // namespace tela::cuda

namespace tela::os {
namespace {

void pop_scope(std::uint64_t& token, bool commit_scope) noexcept {
  if (!token) return;
  {
    auto& st = ram_budget_state();
    std::lock_guard lock(st.mu);
    if (const auto it = std::ranges::find(st.stack, token, &RamBudgetState::Entry::id); it != st.stack.end() && it != st.stack.begin()) {
      if (commit_scope) st.stack[0].value = it->value;
      st.stack.erase(it);
    }
  }
  token = 0;
  cuda::sync_ram_budget_state();
}

}  // namespace

std::size_t currently_pinned_bytes() noexcept {
  const auto lim = cuda::memory_ledger().inspect({admission::ResourceKind::pin, 0});
  return lim ? lim->account.owned_bytes + lim->account.pending_owned_bytes : 0;
}
std::optional<std::size_t> explicit_host_ram_budget_bytes() noexcept {
  auto& st = ram_budget_state(); std::lock_guard lock(st.mu); return st.stack.back().value;
}
std::size_t host_ram_budget_bytes() noexcept { return explicit_host_ram_budget_bytes().value_or(host_ram_env_bytes()); }
void set_host_ram_budget_bytes(std::size_t bytes) noexcept {
  { auto& st = ram_budget_state(); std::lock_guard lock(st.mu); st.stack[0].value = bytes; }
  cuda::sync_ram_budget_state();
}
void clear_host_ram_budget_bytes() noexcept {
  { auto& st = ram_budget_state(); std::lock_guard lock(st.mu); st.stack[0].value.reset(); }
  cuda::sync_ram_budget_state();
}
ScopedRamBudget::ScopedRamBudget(std::optional<std::size_t> next_bytes, bool apply) noexcept {
  if (!apply) return;
  { auto& st = ram_budget_state(); std::lock_guard lock(st.mu); st.stack.push_back({token_ = ++st.next_id, next_bytes}); }
  cuda::sync_ram_budget_state();
}
void ScopedRamBudget::commit() noexcept { pop_scope(token_, true); }
ScopedRamBudget::~ScopedRamBudget() noexcept { pop_scope(token_, false); }

void require_host_ram(std::size_t need_bytes, std::string_view label, const HostMemInfo* mem_override) {
  if (!need_bytes) return;
  HostCapacity cap{};
  if (mem_override) cap.memory = *mem_override;
  else { cuda::refresh_host_memory(); cap = host_capacity(); }
  const HostMemInfo& mem = cap.memory;
  if (!mem.total_bytes) return;
  const std::size_t budget = cap.budget_cap_bytes, eff_avail = mem.effective_available_bytes();
  const std::size_t reserve_base = host_reserve_bytes(budget > 0 ? std::min(mem.total_bytes, budget) : mem.total_bytes);
  // Cap the real-host guard reserve at 1 GiB: on a 32 GiB workstation the default total/8
  // (3.96 GiB) exceeds the free RAM left after a 20+ GiB DiT stays resident, so a
  // 0.14 GiB decoded-frame allocation gets rejected even though physical RAM is available.
  // Synthetic callers (mem_override) keep the original reserve so the CPU guard test still holds.
  const std::size_t reserve =
      mem_override ? reserve_base : std::min<std::size_t>(reserve_base, std::size_t(1) << 30);
  admission::Account acc{.free_bytes = eff_avail, .floor_bytes = reserve};
  if (!mem_override) {
    if (const auto lim = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0})) {
      acc = lim->account; acc.free_bytes = eff_avail; acc.floor_bytes = std::max(acc.floor_bytes, reserve);
    }
    acc.observed_used_bytes = std::max(acc.observed_used_bytes, process_private_rss_bytes());
    if (budget > 0) {
      const std::size_t cap_eff = vram::sat_sub(budget, reserve);
      acc.cap_bytes = acc.cap_bytes ? std::min(*acc.cap_bytes, cap_eff) : cap_eff;
    }
  }
  const admission::Shortfall gap = acc.check(need_bytes, need_bytes);
  if (!gap.max_bytes()) return;
  constexpr double k_gib = double(std::size_t(1) << 30);
  const std::size_t phys_head = vram::sat_sub(eff_avail, acc.floor_bytes);
  const std::size_t used_own = vram::sat_add(std::max(acc.owned_bytes, acc.observed_used_bytes), acc.pending_owned_bytes);
  const std::size_t head = acc.cap_bytes ? std::min(phys_head, vram::sat_sub(*acc.cap_bytes, used_own)) : phys_head;
  std::string msg = std::format(
      "{}: needs {:.2f} GiB host RAM, but only {:.2f} GiB headroom is available (available={:.2f} GiB{}, reserve={:.2f} GiB, total={:.2f} GiB{}); shorten the clip, lower resolution, {}use a streaming upscaler{}",
      label.empty() ? std::string_view("host allocation") : label, double(need_bytes) / k_gib, double(head) / k_gib,
      double(mem.available_bytes) / k_gib,
      mem.commit_available_bytes < mem.available_bytes
          ? std::format(", commit_available={:.2f} GiB, effective={:.2f} GiB", double(mem.commit_available_bytes) / k_gib, double(eff_avail) / k_gib)
          : std::string{},
      double(reserve) / k_gib, double(mem.total_bytes) / k_gib,
      budget > 0 ? std::format(", --ram-budget={:.2f} GiB", double(budget) / k_gib) : std::string{},
      gap.is_ownership() ? "" : "or ", gap.is_ownership() ? ", or raise --ram-budget" : "");
  throw std::runtime_error(msg);
}

}  // namespace tela::os
