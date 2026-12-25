#include "common/test_support.h"
#include "core/os.h"
#include "gpu/profile.h"
#include "gpu/memory_plan.h"

#include <array>
#include <barrier>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;
namespace gpu = tela::gpu;
namespace vram = tela::vram;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

void test_wsl_osrelease_and_concurrent_is_wsl() {
  using os::detail::is_wsl_osrelease;
  require(is_wsl_osrelease("5.15.153.1-microsoft-standard-WSL2\n"), "standard WSL2 osrelease");
  require(is_wsl_osrelease("6.6.36-MICROSOFT-standard\r\n"), "uppercase MICROSOFT with CRLF");
  require(is_wsl_osrelease("6.6.0-custom-WsL-kernel"), "mixed-case WSL substring");
  constexpr char k_embedded_nul[] = "6.6.0\0microsoft-wsl2";
  require(is_wsl_osrelease(std::string_view(k_embedded_nul, sizeof(k_embedded_nul) - 1)),
          "embedded NUL before microsoft still detected");
  require(!is_wsl_osrelease("6.8.0-49-generic\n"), "native Linux kernel is not WSL");
  require(!is_wsl_osrelease(""), "empty osrelease is not WSL");

  const bool expected = os::is_wsl();
  constexpr int k_threads = 16;
  std::barrier start(k_threads);
  std::array<bool, k_threads> ok{};
  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    workers.emplace_back([&, t] {
      start.arrive_and_wait();
      bool all_match = true;
      for (int i = 0; i < 256; ++i) all_match = all_match && (os::is_wsl() == expected);
      ok[static_cast<std::size_t>(t)] = all_match;
    });
  }
  for (std::thread& w : workers) w.join();
  for (bool v : ok) require(v, "16-thread os::is_wsl() returns consistent cached result");

  require(os::detail::supports_vmm_ram_parking(true, false), "native Linux supports VMM RAM parking");
  require(!os::detail::supports_vmm_ram_parking(true, true), "WSL2 disables VMM RAM parking");
  require(!os::detail::supports_vmm_ram_parking(false, false), "non-Linux disables Linux VMM RAM parking");
  require(!os::detail::supports_vmm_ram_parking(false, true), "non-Linux WSL flag disables VMM RAM parking");
}

void test_resolve_is_wddm_truth_table() {
  require(gpu::resolve_is_wddm(true, false, false, 0), "Windows discrete WDDM");
  require(!gpu::resolve_is_wddm(true, false, false, 1), "Windows discrete TCC is not WDDM");
  require(!gpu::resolve_is_wddm(true, false, true, 0), "Windows integrated UMA is not WDDM");
  require(gpu::resolve_is_wddm(false, true, false, 0), "WSL2 discrete is WDDM");
  require(!gpu::resolve_is_wddm(false, true, true, 0), "WSL2 integrated UMA is not WDDM");
  require(!gpu::resolve_is_wddm(false, false, false, 0), "native Linux discrete is not WDDM");
}

void test_vram_floors_4gb_to_96gb() {
  struct Tier {
    std::size_t vram_gb;
    std::size_t expect_wddm_mib;
  };
  constexpr Tier tiers[] = {
      {4, 448}, {6, 640}, {8, 640}, {10, 960}, {12, 960}, {15, 1280}, {16, 1280}, {24, 1280}, {32, 1280}, {96, 1280},
  };
  for (const Tier& t : tiers) {
    const std::size_t total = t.vram_gb * GiB;
    const std::size_t wddm_steady = vram::steady_floor_bytes(true, total);
    const std::size_t wddm_startup = vram::startup_floor_bytes(true, total, total);
    require(wddm_steady == t.expect_wddm_mib * MiB, "WDDM steady floor matches tier");
    require(wddm_startup >= wddm_steady, "WDDM startup floor >= steady floor (no inversion)");

    const std::size_t linux_steady = vram::steady_floor_bytes(false, total);
    const std::size_t linux_startup = vram::startup_floor_bytes(false, total, total);
    require(linux_steady == 128 * MiB, "native Linux steady floor is 128 MiB");
    require(linux_startup == vram::safety_bytes(total), "native Linux startup floor matches safety_bytes");
    require(vram::steady_floor_bytes(true, total, 700 * MiB) == 700 * MiB, "explicit reserve overrides steady floor");
    require(vram::startup_floor_bytes(true, total, total, 700 * MiB) == 700 * MiB,
            "explicit reserve overrides startup floor");
  }
}

void test_wsl2_pin_cap_linux_cma_and_windows_dxgi() {
  const os::HostMemInfo mem64{64 * GiB, 52 * GiB, 52 * GiB, 0};
  require(os::host_pin_free_bytes(mem64, 0, std::nullopt, false, false) == 48 * GiB,
          "native Linux grants 75% host pin cap");
  require(os::host_pin_free_bytes(mem64, 0, std::nullopt, false, true) == 32 * GiB,
          "WSL2 enforces 50% host pin cap");

  const os::HostMemInfo win32{32 * GiB, 28 * GiB, 28 * GiB, 0};
  require(os::host_pin_free_bytes(win32, 0, std::nullopt, true, false, std::nullopt) == 16 * GiB,
          "Windows 32 GiB without DXGI uses 50% cap (no 35% <=48 GiB cliff)");
  require(os::host_pin_free_bytes(win32, 0, std::nullopt, true, false, 11 * GiB) == 11 * GiB,
          "Windows 32 GiB caps pin budget to DXGI non-local budget");
  require(os::host_pin_free_bytes(win32, 0, 20 * GiB, true, false, 11 * GiB) == 20 * GiB,
          "explicit pin limit overrides DXGI non-local budget");

  constexpr std::string_view k_meminfo_zero = "MemTotal: 32768000 kB\nCmaTotal: 8388608 kB\nCmaFree: 0 kB\n";
  require(os::detail::parse_proc_meminfo_cma_free_bytes(k_meminfo_zero) == 0, "CmaFree=0 parses 0 (ignores CmaTotal)");
  require(os::detail::apply_linux_cma_free_adjustment(10 * GiB, 0) == 10 * GiB, "CmaFree=0 subtracts nothing");
  require(os::detail::apply_linux_cma_free_adjustment(10 * GiB, 256 * MiB - 1024) == 10 * GiB,
          "CmaFree < 256 MiB threshold subtracts nothing");
  require(os::detail::apply_linux_cma_free_adjustment(10 * GiB, 256 * MiB) == 10 * GiB - 256 * MiB,
          "CmaFree == 256 MiB subtracts 256 MiB");
  require(os::detail::apply_linux_cma_free_adjustment(128 * MiB, 512 * MiB) == 0,
          "CmaFree > MemAvailable saturates at 0");
  constexpr std::string_view k_meminfo_512 = "MemAvailable: 16777216 kB\r\nCmaFree:   524288 kB\r\n";
  require(os::detail::parse_proc_meminfo_cma_free_bytes(k_meminfo_512) == 512 * MiB,
          "CmaFree parses KiB with CRLF");
}

void test_iommu_and_pagefile_helpers() {
  require(os::detail::is_translating_iommu_type("DMA"), "DMA is translating");
  require(os::detail::is_translating_iommu_type("  DMA-FQ\n"), "DMA-FQ is translating");
  require(!os::detail::is_translating_iommu_type("identity"), "identity is not translating");

  const fs::path root = check::scratch("iommu_synth");
  std::error_code ec;
  fs::remove_all(root, ec);
  const fs::path dev = root / "pci_0000_01_00_0";
  fs::create_directories(dev / "iommu_group");
  {
    std::ofstream(dev / "vendor") << "0x10de\n";
    std::ofstream(dev / "class") << "0x030000\n";
    std::ofstream(dev / "iommu_group" / "type") << "identity\n";
  }
  require(!os::detail::sysfs_gpu_iommu_is_translating(root), "identity IOMMU returns false");
  { std::ofstream(dev / "iommu_group" / "type") << "DMA-FQ\n"; }
  require(os::detail::sysfs_gpu_iommu_is_translating(root), "DMA-FQ IOMMU returns true");
  fs::remove_all(root, ec);

  require(os::detail::pagefile_drive(L"\\??\\c:\\pagefile.sys") == std::optional<wchar_t>(L'C'),
          "pagefile_drive parses lowercase NT drive");
  require(!os::detail::pagefile_drive(L"\\Device\\HarddiskVolume1\\pagefile.sys").has_value(),
          "pagefile_drive ignores driveless NT path");
  const os::detail::Pagefile pf[] = {
      {4 * GiB, 16 * GiB, 10 * GiB, L'C'},
      {2 * GiB, 6 * GiB, 10 * GiB, L'C'},
      {1 * GiB, 5 * GiB, 20 * GiB, L'D'},
  };
  require(os::detail::pagefile_growth_bytes(pf) == (6 * GiB) + (4 * GiB),
          "pagefile_growth_bytes aggregates per drive and leaves 4 GiB drive reserve");
}

}  // namespace

int main() {
  return check::run("wsl2_wddm_matrix", [] {
    test_wsl_osrelease_and_concurrent_is_wsl();
    test_resolve_is_wddm_truth_table();
    test_vram_floors_4gb_to_96gb();
    test_wsl2_pin_cap_linux_cma_and_windows_dxgi();
    test_iommu_and_pagefile_helpers();
  });
}
