cmake_minimum_required(VERSION 3.24)

# Default to all major GPU architectures supported by the installed CUDA Toolkit (+ PTX JIT).
# Pass -DCMAKE_CUDA_ARCHITECTURES=native for faster single-GPU local builds.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES all-major)
endif()

project(grass_sim
    VERSION 0.1.0
    LANGUAGES CXX CUDA
)

# ---------------------------------------------------------------------------
# Global Language Settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# Enforce clean Windows definitions across all targets
add_compile_definitions(
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    UNICODE
    _UNICODE
)

find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# Core Library: CUDA 13.5 + DX12/DXR 1.1 Zero-Copy Interop Foundation
# ---------------------------------------------------------------------------
add_library(grass_core STATIC
    src/core/types.h
    src/core/cuda_context.h
    src/core/cuda_context.cu
    src/core/dx12_context.h
    src/core/dx12_context.cpp
    src/core/mcp_http_bridge.h
    src/core/mcp_http_bridge.cpp
)

target_include_directories(grass_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(grass_core PUBLIC
    CUDA::cudart
    d3d12
    dxgi
    dxguid
    ws2_32
)

target_compile_options(grass_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /EHsc>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --use_fast_math -Xcompiler=/W4,/EHsc>
)

set_target_properties(grass_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ---------------------------------------------------------------------------
# Soil Library: Phase 1 (3D Implicit Richards Hydrology) + Phase 2 (MLS-MPM)
# ---------------------------------------------------------------------------
add_library(grass_soil STATIC
    src/soil/richards_solver.h
    src/soil/richards_solver.cu
    src/soil/mpm_soil.h
    src/soil/mpm_soil.cu
    src/soil/rain_particles.h
    src/soil/rain_particles.cu
)

target_link_libraries(grass_soil PUBLIC
    grass_core
)

target_compile_options(grass_soil PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /EHsc>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
)

set_target_properties(grass_soil PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ---------------------------------------------------------------------------
# Plant Library: Phase 3 (Cellular Grass Shoot) + Phase 4 (Coupled Roots)
# ---------------------------------------------------------------------------
add_library(grass_plant STATIC
    src/plant/cellular_grass.h
    src/plant/cellular_grass.cu
    src/plant/root_system.h
    src/plant/root_system.cu
)

target_link_libraries(grass_plant PUBLIC
    grass_soil
)

target_compile_options(grass_plant PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /EHsc>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
)

set_target_properties(grass_plant PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ---------------------------------------------------------------------------
# Dear ImGui (DX12 + Win32 Backend)
# ---------------------------------------------------------------------------
add_library(imgui_dx12 STATIC
    third_party/imgui/imgui.cpp
    third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp
    third_party/imgui/imgui_widgets.cpp
    third_party/imgui/backends/imgui_impl_win32.cpp
    third_party/imgui/backends/imgui_impl_dx12.cpp
)
target_include_directories(imgui_dx12 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui/backends
)
target_link_libraries(imgui_dx12 PUBLIC d3d12 dxgi)

# ---------------------------------------------------------------------------
# Render Library: Phase 5 (Zero-Copy CUDA-DX12 + DXR 1.1 Hardware Ray Tracing)
# ---------------------------------------------------------------------------
add_library(grass_render STATIC
    src/render/mesh_interop.h
    src/render/mesh_interop.cu
    src/render/dxr_viewer.h
    src/render/dxr_viewer.cpp
)

target_link_libraries(grass_render PUBLIC
    grass_plant
    imgui_dx12
)

target_compile_options(grass_render PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /EHsc>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
)

set_target_properties(grass_render PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ---------------------------------------------------------------------------
# DXR 1.1 HLSL 6.6 Shader Compilation (dxc.exe from Windows 11 SDK)
# ---------------------------------------------------------------------------
find_program(DXC_EXECUTABLE
    NAMES dxc dxc.exe
    HINTS
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64"
        "C:/Program Files (x86)/Windows Kits/10/bin/x64"
    REQUIRED
)

set(GRASS_RT_HLSL "${CMAKE_CURRENT_SOURCE_DIR}/shaders/grass_rt.hlsl")
set(GRASS_RT_DXIL "${CMAKE_CURRENT_BINARY_DIR}/grass_rt.dxil")
set(PROC_TEX_HLSL "${CMAKE_CURRENT_SOURCE_DIR}/shaders/proc_textures.hlsl")
set(PROC_TEX_DXIL "${CMAKE_CURRENT_BINARY_DIR}/proc_textures.dxil")

add_custom_command(
    OUTPUT "${GRASS_RT_DXIL}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_6 -E CSMain -O3 -Fo "${GRASS_RT_DXIL}" "${GRASS_RT_HLSL}"
    DEPENDS "${GRASS_RT_HLSL}"
    COMMENT "Compiling DXR 1.1 HLSL 6.6 shader grass_rt.hlsl -> grass_rt.dxil"
    VERBATIM
)

add_custom_command(
    OUTPUT "${PROC_TEX_DXIL}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_6 -E CSMain -O3 -Fo "${PROC_TEX_DXIL}" "${PROC_TEX_HLSL}"
    DEPENDS "${PROC_TEX_HLSL}"
    COMMENT "Compiling procedural texture compute shader proc_textures.hlsl -> proc_textures.dxil"
    VERBATIM
)

add_custom_target(grass_shaders ALL DEPENDS "${GRASS_RT_DXIL}" "${PROC_TEX_DXIL}")

# ---------------------------------------------------------------------------
# Main Interactive DXR 1.1 Terrarium Application
# ---------------------------------------------------------------------------
add_executable(grass_sim src/main.cpp)
target_link_libraries(grass_sim PRIVATE grass_render)
add_dependencies(grass_sim grass_shaders)
add_custom_command(TARGET grass_sim POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${GRASS_RT_DXIL}" "$<TARGET_FILE_DIR:grass_sim>/grass_rt.dxil"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${PROC_TEX_DXIL}" "$<TARGET_FILE_DIR:grass_sim>/proc_textures.dxil"
)

# ---------------------------------------------------------------------------
# CTest Suite (Mandatory verification for every phase and module)
# ---------------------------------------------------------------------------
include(CTest)

if(BUILD_TESTING)
    add_executable(test_cuda_device tests/test_cuda_device.cu)
    target_link_libraries(test_cuda_device PRIVATE grass_core)
    target_compile_options(test_cuda_device PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME CudaDeviceSanity COMMAND test_cuda_device)

    add_executable(test_dx12_interop tests/test_dx12_interop.cu)
    target_link_libraries(test_dx12_interop PRIVATE grass_core)
    target_compile_options(test_dx12_interop PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME Dx12CudaZeroCopyInterop COMMAND test_dx12_interop)

    add_executable(test_richards_3d tests/test_richards_3d.cu)
    target_link_libraries(test_richards_3d PRIVATE grass_soil)
    target_compile_options(test_richards_3d PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME Richards3DHydrology COMMAND test_richards_3d)

    add_executable(test_mpm_soil tests/test_mpm_soil.cu)
    target_link_libraries(test_mpm_soil PRIVATE grass_soil)
    target_compile_options(test_mpm_soil PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME MpmGranularSoil COMMAND test_mpm_soil)

    add_executable(test_cellular_grass tests/test_cellular_grass.cu)
    target_link_libraries(test_cellular_grass PRIVATE grass_plant)
    target_compile_options(test_cellular_grass PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME CellularGrassBiophysics COMMAND test_cellular_grass)

    add_executable(test_root_soil_coupling tests/test_root_soil_coupling.cu)
    target_link_libraries(test_root_soil_coupling PRIVATE grass_plant)
    target_compile_options(test_root_soil_coupling PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME CoupledRootSoilExchange COMMAND test_root_soil_coupling)

    add_executable(test_rt_scene tests/test_rt_scene.cu)
    target_link_libraries(test_rt_scene PRIVATE grass_render)
    target_compile_options(test_rt_scene PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME ZeroCopyDxrBlasRefit COMMAND test_rt_scene)

    add_executable(test_ecosystem_litter tests/test_ecosystem_litter.cu)
    target_link_libraries(test_ecosystem_litter PRIVATE grass_plant)
    target_compile_options(test_ecosystem_litter PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME EcosystemLitterBiophysics COMMAND test_ecosystem_litter)

    add_executable(test_growth_tillering tests/test_growth_tillering.cu)
    target_link_libraries(test_growth_tillering PRIVATE grass_plant)
    target_compile_options(test_growth_tillering PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME GrowthZoneFreeListAndTillering COMMAND test_growth_tillering)

    add_executable(test_farquhar_medlyn_heat tests/test_farquhar_medlyn_heat.cu)
    target_link_libraries(test_farquhar_medlyn_heat PRIVATE grass_plant)
    target_compile_options(test_farquhar_medlyn_heat PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME FarquharMedlynAndSoilHeat COMMAND test_farquhar_medlyn_heat)

    add_executable(test_mortality_turnover tests/test_mortality_turnover.cu)
    target_link_libraries(test_mortality_turnover PRIVATE grass_plant)
    target_compile_options(test_mortality_turnover PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME MortalityAndDeterminateTurnover COMMAND test_mortality_turnover)

    add_executable(test_hypoxia_root_turnover tests/test_hypoxia_root_turnover.cu)
    target_link_libraries(test_hypoxia_root_turnover PRIVATE grass_plant)
    target_compile_options(test_hypoxia_root_turnover PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME WaterloggingHypoxiaAndRootTurnover COMMAND test_hypoxia_root_turnover)

    add_executable(test_diurnal_rfr_shading tests/test_diurnal_rfr_shading.cu)
    target_link_libraries(test_diurnal_rfr_shading PRIVATE grass_plant)
    target_compile_options(test_diurnal_rfr_shading PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME DiurnalCycleAndLocalRFRShading COMMAND test_diurnal_rfr_shading)

    add_executable(grass_reality_audit tests/grass_reality_audit.cu)
    target_link_libraries(grass_reality_audit PRIVATE grass_plant)
    target_compile_options(grass_reality_audit PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME RealTimeLoliumAgronomy COMMAND grass_reality_audit)

    add_executable(test_disturbance_biomechanics tests/test_disturbance_biomechanics.cu)
    target_link_libraries(test_disturbance_biomechanics PRIVATE grass_plant)
    target_compile_options(test_disturbance_biomechanics PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME DisturbanceBiomechanicsAndPonding COMMAND test_disturbance_biomechanics)

    add_executable(test_blade_ribbons_lifecycle tests/test_blade_ribbons_lifecycle.cu)
    target_link_libraries(test_blade_ribbons_lifecycle PRIVATE grass_plant)
    target_compile_options(test_blade_ribbons_lifecycle PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME UnifiedRibbonsAndShrivelingLifecycle COMMAND test_blade_ribbons_lifecycle)

    add_executable(test_boundary_seeder_plotsize tests/test_boundary_seeder_plotsize.cu)
    target_link_libraries(test_boundary_seeder_plotsize PRIVATE grass_plant)
    target_compile_options(test_boundary_seeder_plotsize PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME BoundaryStabilitySeederAndPlotSize COMMAND test_boundary_seeder_plotsize)

    add_executable(test_seeder_and_footprints tests/test_seeder_and_footprints.cu)
    target_link_libraries(test_seeder_and_footprints PRIVATE grass_render grass_plant)
    target_compile_options(test_seeder_and_footprints PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME HighCapacitySeederAndFootprints COMMAND test_seeder_and_footprints)

    add_executable(test_sky_and_rain_particles tests/test_sky_and_rain_particles.cu)
    target_link_libraries(test_sky_and_rain_particles PRIVATE grass_render grass_soil)
    target_compile_options(test_sky_and_rain_particles PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME SkyAnd3DRainParticles COMMAND test_sky_and_rain_particles)

    add_executable(test_mcp_bridge tests/test_mcp_bridge.cpp)
    target_link_libraries(test_mcp_bridge PRIVATE grass_render)
    add_test(NAME McpLoopbackBridge COMMAND test_mcp_bridge)

    add_executable(test_root_organism_cutaway tests/test_root_organism_cutaway.cu)
    target_link_libraries(test_root_organism_cutaway PRIVATE grass_render grass_plant)
    target_compile_options(test_root_organism_cutaway PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME OneOrganismRootCutaway COMMAND test_root_organism_cutaway)

    add_executable(test_inter_blade_contact tests/test_inter_blade_contact.cu)
    target_link_libraries(test_inter_blade_contact PRIVATE grass_plant)
    target_compile_options(test_inter_blade_contact PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME InterBladeSpatialContact COMMAND test_inter_blade_contact)

    add_executable(test_phytomer_tillers tests/test_phytomer_tillers.cu)
    target_link_libraries(test_phytomer_tillers PRIVATE grass_plant)
    target_compile_options(test_phytomer_tillers PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME MultiLeafTillerPhytomers COMMAND test_phytomer_tillers)

    add_executable(test_repro_bolting tests/test_repro_bolting.cu)
    target_link_libraries(test_repro_bolting PRIVATE grass_plant)
    target_compile_options(test_repro_bolting PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME ReproductiveBoltingReseeding COMMAND test_repro_bolting)

    add_executable(test_dew_frost tests/test_dew_frost.cu)
    target_link_libraries(test_dew_frost PRIVATE grass_plant)
    target_compile_options(test_dew_frost PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME LeafEnergyDewFrost COMMAND test_dew_frost)

    add_executable(test_honami_wind tests/test_honami_wind.cu)
    target_link_libraries(test_honami_wind PRIVATE grass_plant)
    target_compile_options(test_honami_wind PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME HonamiCanopyWindWaves COMMAND test_honami_wind)

    add_executable(test_soil_ph_npk_amf tests/test_soil_ph_npk_amf.cu)
    target_link_libraries(test_soil_ph_npk_amf PRIVATE grass_plant)
    target_compile_options(test_soil_ph_npk_amf PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME SoilPhNpkAndAmfSymbiosis COMMAND test_soil_ph_npk_amf)

    add_executable(test_cultivar_endophyte tests/test_cultivar_endophyte.cu)
    target_link_libraries(test_cultivar_endophyte PRIVATE grass_plant)
    target_compile_options(test_cultivar_endophyte PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4,/EHsc>
    )
    add_test(NAME CultivarAndEpichloeEndophyte COMMAND test_cultivar_endophyte)
endif()
