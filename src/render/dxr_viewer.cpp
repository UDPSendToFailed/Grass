#include "render/dxr_viewer.h"

#include "imgui.h"
#include "imgui_impl_dx12.h"
#include "imgui_impl_win32.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace grass {

namespace {

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4324)
#endif
struct alignas(256) FrameConstants {
    float cam_pos[4];
    float cam_right[4];
    float cam_up[4];
    float cam_forward[4];
    float sun_dir[4];
    uint32_t width;
    uint32_t height;
    uint32_t overlay_mode;
    uint32_t frame_seed;
    float gfx_params[4];     // x=exposure, y=sss_strength, z=gi_samples, w=backdrop
    float weather_params[4]; // x=rain_mm_hr, y=wind_x, z=wind_z, w=time_s
    float tool_cursor[4];    // xyz=3D tool hit point, w=radius
    float fp_params[4];      // x=fp_mode, y=tool_mode, z=soil_top_y, w=0
};

void helpMarker(const char* desc) {
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 28.0f);
        ImGui::TextUnformatted(desc);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

void checkHr(HRESULT hr, const char* msg) {
    if (FAILED(hr)) {
        throw std::runtime_error(std::string("DxrViewer DX12 error: ") + msg);
    }
}

std::vector<uint8_t> readBinaryFile(const std::wstring& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        // Fallback to executable directory so launching from any working directory (e.g. .\build\Release\grass_sim.exe) works
        wchar_t exe_buf[MAX_PATH]{};
        const DWORD len = GetModuleFileNameW(nullptr, exe_buf, MAX_PATH);
        if (len > 0 && len < MAX_PATH) {
            std::wstring exe_dir(exe_buf, len);
            const size_t slash = exe_dir.find_last_of(L"\\/");
            if (slash != std::wstring::npos) {
                f.open(exe_dir.substr(0, slash + 1) + path, std::ios::binary | std::ios::ate);
            }
        }
    }
    if (!f) {
        throw std::runtime_error("Failed to open compiled DXIL shader file");
    }
    const std::streamsize sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(data.data()), sz)) {
        throw std::runtime_error("Failed to read DXIL shader file");
    }
    return data;
}

} // namespace

DxrViewer::DxrViewer(const Dx12Context& dx12,
                     ZeroCopyRtScene& rt_scene,
                     const std::wstring& shader_dxil_path,
                     uint32_t width,
                     uint32_t height)
    : width_(width), height_(height) {
    createWindow(width_, height_);
    createSwapChainAndTargets(dx12);
    createComputePipeline(dx12, shader_dxil_path);
    createProceduralTexturePipeline(dx12, shader_dxil_path);
    createDescriptorHeap(dx12, rt_scene);

    checkHr(dx12.device()->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&frame_fence_)), "CreateFence");
    fence_event_ = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!fence_event_) {
        throw std::runtime_error("CreateEvent failed in DxrViewer");
    }

    // Initialize Dear ImGui (Win32 + DX12 1.92 InitInfo)
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.WindowBorderSize = 1.0f;
    style.Colors[ImGuiCol_WindowBg] = ImVec4(0.08f, 0.09f, 0.11f, 0.86f);

    ImGui_ImplWin32_Init(hwnd_);

    ImGui_ImplDX12_InitInfo init_info{};
    init_info.Device = dx12.device();
    init_info.CommandQueue = dx12.commandQueue();
    init_info.NumFramesInFlight = static_cast<int>(kFrameCount);
    init_info.RTVFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
    init_info.DSVFormat = DXGI_FORMAT_UNKNOWN;
    init_info.UserData = this;
    init_info.SrvDescriptorHeap = imgui_srv_heap_.Get();
    init_info.SrvDescriptorAllocFn = [](ImGui_ImplDX12_InitInfo* info,
                                        D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu,
                                        D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu) {
        auto* self = static_cast<DxrViewer*>(info->UserData);
        const uint32_t idx = self->imgui_srv_next_++;
        D3D12_CPU_DESCRIPTOR_HANDLE cpu = self->imgui_srv_heap_->GetCPUDescriptorHandleForHeapStart();
        D3D12_GPU_DESCRIPTOR_HANDLE gpu = self->imgui_srv_heap_->GetGPUDescriptorHandleForHeapStart();
        cpu.ptr += static_cast<SIZE_T>(idx) * self->imgui_srv_inc_;
        gpu.ptr += static_cast<UINT64>(idx) * self->imgui_srv_inc_;
        *out_cpu = cpu;
        *out_gpu = gpu;
    };
    init_info.SrvDescriptorFreeFn = [](ImGui_ImplDX12_InitInfo*, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_GPU_DESCRIPTOR_HANDLE) {};
    ImGui_ImplDX12_Init(&init_info);
}

DxrViewer::~DxrViewer() {
    ImGui_ImplDX12_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    if (fence_event_) CloseHandle(fence_event_);
    if (hwnd_) DestroyWindow(hwnd_);
}

LRESULT CALLBACK DxrViewer::wndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) {
        return TRUE;
    }

    auto* self = reinterpret_cast<DxrViewer*>(GetWindowLongPtr(hwnd, GWLP_USERDATA));
    if (!self) {
        return DefWindowProc(hwnd, msg, wp, lp);
    }

    const bool ui_wants_mouse = (ImGui::GetCurrentContext() != nullptr) && ImGui::GetIO().WantCaptureMouse;

    switch (msg) {
    case WM_SIZE:
        if (wp != SIZE_MINIMIZED) {
            const uint32_t nw = static_cast<uint32_t>(LOWORD(lp));
            const uint32_t nh = static_cast<uint32_t>(HIWORD(lp));
            if (nw > 0 && nh > 0 && (nw != self->width_ || nh != self->height_)) {
                self->pending_width_ = nw;
                self->pending_height_ = nh;
            }
        }
        return 0;
    case WM_CLOSE:
    case WM_DESTROY:
        self->state_.should_close = true;
        return 0;
    case WM_LBUTTONDOWN:
        if (!ui_wants_mouse) {
            const int x = static_cast<int>(static_cast<int16_t>(LOWORD(lp)));
            const int y = static_cast<int>(static_cast<int16_t>(HIWORD(lp)));
            self->dragging_ = true;
            self->last_mouse_x_ = x;
            self->last_mouse_y_ = y;
            SetCapture(hwnd);
            self->state_.touch_dx = 0.0f;
            self->state_.touch_dz = 0.0f;
            self->updateScissorsRay(x, y, true);
        }
        return 0;
    case WM_LBUTTONUP:
        if (self->dragging_) {
            self->dragging_ = false;
            self->state_.scissors_firing = false;
            ReleaseCapture();
        }
        return 0;
    case WM_RBUTTONDOWN:
        if (!ui_wants_mouse) {
            self->rmb_dragging_ = true;
            self->last_mouse_x_ = static_cast<int>(static_cast<int16_t>(LOWORD(lp)));
            self->last_mouse_y_ = static_cast<int>(static_cast<int16_t>(HIWORD(lp)));
            SetCapture(hwnd);
        }
        return 0;
    case WM_RBUTTONUP:
        if (self->rmb_dragging_) {
            self->rmb_dragging_ = false;
            ReleaseCapture();
        }
        return 0;
    case WM_MOUSEMOVE: {
        const int x = static_cast<int>(static_cast<int16_t>(LOWORD(lp)));
        const int y = static_cast<int>(static_cast<int16_t>(HIWORD(lp)));
        if (self->rmb_dragging_) {
            const float dx_m = static_cast<float>(x - self->last_mouse_x_) * 0.005f;
            const float dy_m = static_cast<float>(y - self->last_mouse_y_) * 0.005f;
            if (self->state_.fp_mode) {
                self->state_.fp_yaw += dx_m;
                self->state_.fp_pitch = std::fmax(-1.35f, std::fmin(1.25f, self->state_.fp_pitch - dy_m));
            } else {
                self->state_.cam_yaw += dx_m * 1.2f;
                self->state_.cam_pitch = std::fmax(-1.2f, std::fmin(1.4f, self->state_.cam_pitch + dy_m * 1.2f));
            }
            self->state_.camera_moved = true;
            self->last_mouse_x_ = x;
            self->last_mouse_y_ = y;
        } else if (self->dragging_) {
            const float prev_x = self->state_.scissors_x;
            const float prev_z = self->state_.scissors_z;
            self->updateScissorsRay(x, y, true);
            self->state_.touch_dx = std::clamp(self->state_.scissors_x - prev_x, -0.025f, 0.025f);
            self->state_.touch_dz = std::clamp(self->state_.scissors_z - prev_z, -0.025f, 0.025f);
            self->last_mouse_x_ = x;
            self->last_mouse_y_ = y;
        } else if (!ui_wants_mouse) {
            self->updateScissorsRay(x, y, false);
        }
        return 0;
    }
    case WM_MOUSEWHEEL:
        if (!ui_wants_mouse) {
            const short delta = GET_WHEEL_DELTA_WPARAM(wp);
            self->state_.cam_distance = std::fmax(0.04f, std::fmin(1.2f,
                self->state_.cam_distance * (delta > 0 ? 0.88f : 1.12f)));
            self->state_.camera_moved = true;
        }
        return 0;
    case WM_KEYDOWN:
        if (!ImGui::GetIO().WantCaptureKeyboard) {
            switch (wp) {
            case VK_ESCAPE: self->state_.should_close = true; break;
            case VK_SPACE:  self->state_.paused = !self->state_.paused; break;
            case 'M':       self->state_.request_mow = true; break;
            case 'T':       self->state_.overlay_mode = (self->state_.overlay_mode + 1u) % 4u; self->state_.camera_moved = true; break;
            default: break;
            }
        }
        return 0;
    default:
        return DefWindowProc(hwnd, msg, wp, lp);
    }
}

void DxrViewer::createWindow(uint32_t width, uint32_t height) {
    WNDCLASSEX wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = &DxrViewer::wndProc;
    wc.hInstance = GetModuleHandle(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"GrassDxrTerrariumClass";
    RegisterClassEx(&wc);

    RECT r{0, 0, static_cast<LONG>(width), static_cast<LONG>(height)};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);

    hwnd_ = CreateWindowEx(
        0, wc.lpszClassName,
        L"Cellular Grass & Soil DXR 1.1 Simulator",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
        r.right - r.left, r.bottom - r.top,
        nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd_) {
        throw std::runtime_error("CreateWindowEx failed");
    }
    SetWindowLongPtr(hwnd_, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));
    ShowWindow(hwnd_, SW_SHOW);
}

void DxrViewer::createSwapChainAndTargets(const Dx12Context& dx12) {
    Microsoft::WRL::ComPtr<IDXGIFactory4> factory;
    checkHr(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");

    DXGI_SWAP_CHAIN_DESC1 scd{};
    scd.BufferCount = kFrameCount;
    scd.Width = width_;
    scd.Height = height_;
    scd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.SampleDesc.Count = 1;

    Microsoft::WRL::ComPtr<IDXGISwapChain1> sc1;
    checkHr(factory->CreateSwapChainForHwnd(dx12.commandQueue(), hwnd_, &scd, nullptr, nullptr, &sc1),
            "CreateSwapChainForHwnd");
    checkHr(sc1.As(&swap_chain_), "SwapChain3");
    frame_index_ = swap_chain_->GetCurrentBackBufferIndex();

    // RTV descriptor heap for ImGui rendering onto SwapChain backbuffers
    D3D12_DESCRIPTOR_HEAP_DESC rtv_hd{};
    rtv_hd.NumDescriptors = kFrameCount;
    rtv_hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    rtv_hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    checkHr(dx12.device()->CreateDescriptorHeap(&rtv_hd, IID_PPV_ARGS(&rtv_heap_)), "CreateRTVHeap");
    rtv_inc_ = dx12.device()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv_h = rtv_heap_->GetCPUDescriptorHandleForHeapStart();

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        checkHr(swap_chain_->GetBuffer(i, IID_PPV_ARGS(&back_buffers_[i])), "GetBuffer");
        dx12.device()->CreateRenderTargetView(back_buffers_[i].Get(), nullptr, rtv_h);
        rtv_h.ptr += rtv_inc_;
        checkHr(dx12.device()->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cmd_allocs_[i])),
                "CreateCommandAllocator");
    }
    checkHr(dx12.device()->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmd_allocs_[0].Get(), nullptr, IID_PPV_ARGS(&cmd_list_)),
            "CreateCommandList");
    cmd_list_->Close();

    auto makeTex2D = [&](DXGI_FORMAT fmt, Microsoft::WRL::ComPtr<ID3D12Resource>& out) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        hp.CreationNodeMask = 1; hp.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = width_; rd.Height = height_;
        rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = fmt; rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        checkHr(dx12.device()->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out)), "CreateTex2D");
    };
    makeTex2D(DXGI_FORMAT_R32G32B32A32_FLOAT, accum_tex_);
    makeTex2D(DXGI_FORMAT_R8G8B8A8_UNORM, output_tex_);

    D3D12_HEAP_PROPERTIES up{};
    up.Type = D3D12_HEAP_TYPE_UPLOAD;
    up.CreationNodeMask = 1; up.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC cbd{};
    cbd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    cbd.Width = sizeof(FrameConstants);
    cbd.Height = 1; cbd.DepthOrArraySize = 1; cbd.MipLevels = 1;
    cbd.SampleDesc.Count = 1; cbd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    checkHr(dx12.device()->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &cbd,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&cb_upload_)), "CreateCB");
}

void DxrViewer::createComputePipeline(const Dx12Context& dx12, const std::wstring& shader_dxil_path) {
    D3D12_DESCRIPTOR_RANGE srv_range{};
    srv_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srv_range.NumDescriptors = 10; // t0..t6 (TLAS+meshes) + t7..t9 (live procedural textures)
    srv_range.BaseShaderRegister = 0;

    D3D12_DESCRIPTOR_RANGE uav_range{};
    uav_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uav_range.NumDescriptors = 2;
    uav_range.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &srv_range;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &uav_range;

    D3D12_STATIC_SAMPLER_DESC linear_wrap{};
    linear_wrap.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    linear_wrap.AddressU = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    linear_wrap.AddressV = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    linear_wrap.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    linear_wrap.MaxLOD = D3D12_FLOAT32_MAX;
    linear_wrap.ShaderRegister = 0;
    linear_wrap.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 3;
    rsd.pParameters = params;
    rsd.NumStaticSamplers = 1;
    rsd.pStaticSamplers = &linear_wrap;

    Microsoft::WRL::ComPtr<ID3DBlob> sig_blob, err_blob;
    checkHr(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig_blob, &err_blob),
            "D3D12SerializeRootSignature");
    checkHr(dx12.device()->CreateRootSignature(0, sig_blob->GetBufferPointer(), sig_blob->GetBufferSize(),
            IID_PPV_ARGS(&root_sig_)), "CreateRootSignature");

    const std::vector<uint8_t> dxil = readBinaryFile(shader_dxil_path);
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc{};
    pso_desc.pRootSignature = root_sig_.Get();
    pso_desc.CS.pShaderBytecode = dxil.data();
    pso_desc.CS.BytecodeLength = dxil.size();
    checkHr(dx12.device()->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&pso_)), "CreateComputePipelineState");
}

void DxrViewer::createProceduralTexturePipeline(const Dx12Context& dx12, const std::wstring& rt_shader_path) {
    // Allocate 3 live procedural Texture2D resources (blade micro 512x1024, soil albedo/normal 1024x1024)
    auto makeProcTex = [&](uint32_t w, uint32_t h, Microsoft::WRL::ComPtr<ID3D12Resource>& out) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        hp.CreationNodeMask = 1; hp.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w; rd.Height = h;
        rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        checkHr(dx12.device()->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out)), "CreateProcTex2D");
    };
    makeProcTex(1024, 2048, blade_proc_tex_);
    makeProcTex(2048, 2048, soil_albedo_proc_tex_);
    makeProcTex(2048, 2048, soil_normal_proc_tex_);

    D3D12_DESCRIPTOR_RANGE uav_range{};
    uav_range.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uav_range.NumDescriptors = 1;
    uav_range.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER params[2]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 8;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &uav_range;

    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 2;
    rsd.pParameters = params;

    Microsoft::WRL::ComPtr<ID3DBlob> sig_blob, err_blob;
    checkHr(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig_blob, &err_blob),
            "D3D12SerializeProcRootSignature");
    checkHr(dx12.device()->CreateRootSignature(0, sig_blob->GetBufferPointer(), sig_blob->GetBufferSize(),
            IID_PPV_ARGS(&proc_root_sig_)), "CreateProcRootSignature");

    std::wstring proc_path = L"proc_textures.dxil";
    const size_t slash = rt_shader_path.find_last_of(L"\\/");
    if (slash != std::wstring::npos) {
        proc_path = rt_shader_path.substr(0, slash + 1) + L"proc_textures.dxil";
    }
    const std::vector<uint8_t> dxil = readBinaryFile(proc_path);
    D3D12_COMPUTE_PIPELINE_STATE_DESC pso_desc{};
    pso_desc.pRootSignature = proc_root_sig_.Get();
    pso_desc.CS.pShaderBytecode = dxil.data();
    pso_desc.CS.BytecodeLength = dxil.size();
    checkHr(dx12.device()->CreateComputePipelineState(&pso_desc, IID_PPV_ARGS(&proc_pso_)), "CreateProcPSO");
}

void DxrViewer::createDescriptorHeap(const Dx12Context& dx12, ZeroCopyRtScene& rt_scene) {
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.NumDescriptors = 15; // 0..9 SRVs, 10..11 RT UAVs, 12..14 ProcTex UAVs
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    checkHr(dx12.device()->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&srv_uav_heap_)), "CreateDescriptorHeap");

    if (!imgui_srv_heap_) {
        D3D12_DESCRIPTOR_HEAP_DESC ihd{};
        ihd.NumDescriptors = 16;
        ihd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        ihd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        checkHr(dx12.device()->CreateDescriptorHeap(&ihd, IID_PPV_ARGS(&imgui_srv_heap_)), "CreateImGuiSrvHeap");
        imgui_srv_inc_ = dx12.device()->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    const UINT inc = imgui_srv_inc_;
    D3D12_CPU_DESCRIPTOR_HANDLE h = srv_uav_heap_->GetCPUDescriptorHandleForHeapStart();

    D3D12_SHADER_RESOURCE_VIEW_DESC tlas_srv{};
    tlas_srv.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    tlas_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    tlas_srv.RaytracingAccelerationStructure.Location = rt_scene.tlasResource()->GetGPUVirtualAddress();
    dx12.device()->CreateShaderResourceView(nullptr, &tlas_srv, h);
    h.ptr += inc;

    auto addStructuredSrv = [&](ID3D12Resource* res, uint32_t count, uint32_t stride) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Format = DXGI_FORMAT_UNKNOWN;
        srv.Buffer.NumElements = count;
        srv.Buffer.StructureByteStride = stride;
        dx12.device()->CreateShaderResourceView(res, &srv, h);
        h.ptr += inc;
    };

    addStructuredSrv(rt_scene.soilVertexBuffer(),  rt_scene.soilStats().vertex_count,  sizeof(RtVertex));
    addStructuredSrv(rt_scene.soilIndexBuffer(),   rt_scene.soilStats().index_count,   sizeof(uint32_t));
    addStructuredSrv(rt_scene.grassVertexBuffer(), rt_scene.grassStats().vertex_count, sizeof(RtVertex));
    addStructuredSrv(rt_scene.grassIndexBuffer(),  rt_scene.grassStats().index_count,  sizeof(uint32_t));
    addStructuredSrv(rt_scene.rootVertexBuffer(),  rt_scene.rootStats().vertex_count,  sizeof(RtVertex));
    addStructuredSrv(rt_scene.rootIndexBuffer(),   rt_scene.rootStats().index_count,   sizeof(uint32_t));

    // Slots 7, 8, 9: Procedural Texture2D SRVs (t7, t8, t9)
    auto addTex2DSrv = [&](ID3D12Resource* res) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        srv.Texture2D.MipLevels = 1;
        dx12.device()->CreateShaderResourceView(res, &srv, h);
        h.ptr += inc;
    };
    addTex2DSrv(blade_proc_tex_.Get());
    addTex2DSrv(soil_albedo_proc_tex_.Get());
    addTex2DSrv(soil_normal_proc_tex_.Get());

    // Slots 10, 11: Raytracing output UAVs (u0, u1)
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav0{};
    uav0.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    uav0.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    dx12.device()->CreateUnorderedAccessView(accum_tex_.Get(), nullptr, &uav0, h);
    h.ptr += inc;

    D3D12_UNORDERED_ACCESS_VIEW_DESC uav1{};
    uav1.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    uav1.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    dx12.device()->CreateUnorderedAccessView(output_tex_.Get(), nullptr, &uav1, h);
    h.ptr += inc;

    // Slots 12, 13, 14: Procedural Texture2D UAVs for live GPU generation
    auto addTex2DUav = [&](ID3D12Resource* res) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        uav.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        dx12.device()->CreateUnorderedAccessView(res, nullptr, &uav, h);
        h.ptr += inc;
    };
    addTex2DUav(blade_proc_tex_.Get());
    addTex2DUav(soil_albedo_proc_tex_.Get());
    addTex2DUav(soil_normal_proc_tex_.Get());
}

void DxrViewer::updateProceduralTextures(ID3D12GraphicsCommandList4* cmd_list) {
    const float litter_norm = std::min(1.0f, static_cast<float>(state_.stat_litter_cells) / 25000.0f);
    const bool soil_dirty = (!proc_tex_initialized_) ||
        (state_.soil_type != last_proc_soil_type_) ||
        (state_.drought_mode != last_proc_drought_) ||
        ((frame_seed_ - last_proc_frame_ >= 30u) && (std::fabs(litter_norm - last_proc_litter_) > 0.12f));

    if (!soil_dirty) return;

    struct ProcConsts {
        uint32_t w, h, mode, soil_type;
        float wetness, humus, litter_mulch, drought_cracks;
    };

    const float wet = state_.drought_mode ? 0.10f : std::min(1.0f, 0.45f + state_.rain_mm_hr * 0.018f);
    const float cracks = state_.drought_mode ? 0.88f : (state_.soil_type == 2 ? 0.25f : 0.05f);
    const float humus = std::min(1.0f, 0.35f + litter_norm * 0.55f);

    ID3D12DescriptorHeap* heaps[] = {srv_uav_heap_.Get()};
    cmd_list->SetDescriptorHeaps(1, heaps);
    cmd_list->SetPipelineState(proc_pso_.Get());
    cmd_list->SetComputeRootSignature(proc_root_sig_.Get());

    D3D12_GPU_DESCRIPTOR_HANDLE gpu_base = srv_uav_heap_->GetGPUDescriptorHandleForHeapStart();

    if (proc_tex_initialized_) {
        D3D12_RESOURCE_BARRIER to_uav[2]{};
        to_uav[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        to_uav[0].Transition.pResource = soil_albedo_proc_tex_.Get();
        to_uav[0].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        to_uav[0].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        to_uav[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

        to_uav[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        to_uav[1].Transition.pResource = soil_normal_proc_tex_.Get();
        to_uav[1].Transition.StateBefore = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        to_uav[1].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        to_uav[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd_list->ResourceBarrier(2, to_uav);
    } else {
        // Generate Lolium blade botanical micro-texture once (1024x2048)
        ProcConsts pc{1024u, 2048u, 0u, static_cast<uint32_t>(state_.soil_type), wet, humus, litter_norm, cracks};
        D3D12_GPU_DESCRIPTOR_HANDLE h_blade = gpu_base;
        h_blade.ptr += 12ULL * imgui_srv_inc_;
        cmd_list->SetComputeRoot32BitConstants(0, 8, &pc, 0);
        cmd_list->SetComputeRootDescriptorTable(1, h_blade);
        cmd_list->Dispatch(1024 / 8, 2048 / 8, 1);
    }

    // Generate live Soil Albedo (2048x2048) and Soil Normal (2048x2048)
    ProcConsts pc_alb{2048u, 2048u, 1u, static_cast<uint32_t>(state_.soil_type), wet, humus, litter_norm, cracks};
    D3D12_GPU_DESCRIPTOR_HANDLE h_alb = gpu_base;
    h_alb.ptr += 13ULL * imgui_srv_inc_;
    cmd_list->SetComputeRoot32BitConstants(0, 8, &pc_alb, 0);
    cmd_list->SetComputeRootDescriptorTable(1, h_alb);
    cmd_list->Dispatch(2048 / 8, 2048 / 8, 1);

    ProcConsts pc_nrm{2048u, 2048u, 2u, static_cast<uint32_t>(state_.soil_type), wet, humus, litter_norm, cracks};
    D3D12_GPU_DESCRIPTOR_HANDLE h_nrm = gpu_base;
    h_nrm.ptr += 14ULL * imgui_srv_inc_;
    cmd_list->SetComputeRoot32BitConstants(0, 8, &pc_nrm, 0);
    cmd_list->SetComputeRootDescriptorTable(1, h_nrm);
    cmd_list->Dispatch(2048 / 8, 2048 / 8, 1);

    D3D12_RESOURCE_BARRIER to_srv[3]{};
    uint32_t num_b = 0;
    auto pushSrv = [&](ID3D12Resource* res) {
        to_srv[num_b].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        to_srv[num_b].Transition.pResource = res;
        to_srv[num_b].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        to_srv[num_b].Transition.StateAfter = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        to_srv[num_b].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        ++num_b;
    };
    if (!proc_tex_initialized_) pushSrv(blade_proc_tex_.Get());
    pushSrv(soil_albedo_proc_tex_.Get());
    pushSrv(soil_normal_proc_tex_.Get());
    cmd_list->ResourceBarrier(num_b, to_srv);

    // Restore DXR RayQuery PSO
    cmd_list->SetPipelineState(pso_.Get());

    proc_tex_initialized_ = true;
    last_proc_soil_type_ = state_.soil_type;
    last_proc_drought_ = state_.drought_mode;
    last_proc_litter_ = litter_norm;
    last_proc_frame_ = frame_seed_;
}

void DxrViewer::pollEvents() {
    MSG msg{};
    while (PeekMessage(&msg, nullptr, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }
}

void DxrViewer::waitForFrame(const Dx12Context& dx12) {
    ++fence_val_;
    checkHr(dx12.commandQueue()->Signal(frame_fence_.Get(), fence_val_), "Signal");
    if (frame_fence_->GetCompletedValue() < fence_val_) {
        checkHr(frame_fence_->SetEventOnCompletion(fence_val_, fence_event_), "SetEvent");
        WaitForSingleObject(fence_event_, INFINITE);
    }
}

void DxrViewer::updateScissorsRay(int mouse_x, int mouse_y, bool fire) {
    float cx = 0.0f, cy_pos = 0.0f, cz = 0.0f;
    float fx = 0.0f, fy = 0.0f, fz = 1.0f;
    if (state_.fp_mode) {
        const float bob = std::sin(state_.fp_stride_accum * 10.5f) * 0.008f;
        cx = state_.fp_x;
        cy_pos = state_.fp_y + bob;
        cz = state_.fp_z;
        const float cp = std::cos(state_.fp_pitch);
        fx = cp * std::sin(state_.fp_yaw);
        fy = std::sin(state_.fp_pitch);
        fz = cp * std::cos(state_.fp_yaw);
    } else {
        const float cp = std::cos(state_.cam_pitch), sp = std::sin(state_.cam_pitch);
        const float cy = std::cos(state_.cam_yaw),   sy = std::sin(state_.cam_yaw);
        cx = state_.target_x + state_.cam_distance * cp * sy;
        cy_pos = state_.target_y + state_.cam_distance * sp;
        cz = state_.target_z + state_.cam_distance * cp * cy;

        fx = state_.target_x - cx; fy = state_.target_y - cy_pos; fz = state_.target_z - cz;
        const float flen = std::sqrt(fx*fx + fy*fy + fz*fz + 1e-12f);
        fx /= flen; fy /= flen; fz /= flen;
    }

    float rx = -fz, rz = fx;
    const float rlen = std::sqrt(rx*rx + rz*rz + 1e-12f);
    rx /= rlen; rz /= rlen;
    const float ux = -rz * fy, uy = rz * fx - rx * fz, uz = rx * fy;

    const float u = (static_cast<float>(mouse_x) + 0.5f) / static_cast<float>(width_);
    const float v = (static_cast<float>(mouse_y) + 0.5f) / static_cast<float>(height_);
    const float ndc_x = u * 2.0f - 1.0f;
    const float ndc_y = 1.0f - v * 2.0f;
    const float aspect = static_cast<float>(width_) / static_cast<float>(height_);
    const float fov_tan = 0.48f;

    float dx = fx + rx * (ndc_x * aspect * fov_tan) + ux * (ndc_y * fov_tan);
    float dy = fy + uy * (ndc_y * fov_tan);
    float dz = fz + rz * (ndc_x * aspect * fov_tan) + uz * (ndc_y * fov_tan);
    const float dlen = std::sqrt(dx*dx + dy*dy + dz*dz + 1e-12f);
    dx /= dlen; dy /= dlen; dz /= dlen;

    const float plane_y = (state_.tool_mode == 1) ? state_.mow_height_m
                        : ((state_.tool_mode == 0) ? (state_.soil_top_y + 0.030f) : state_.soil_top_y);
    if (std::fabs(dy) > 1e-4f) {
        const float t = (plane_y - cy_pos) / dy;
        if (t > 0.0f && t < 6.0f) {
            state_.scissors_x = cx + dx * t;
            state_.scissors_y = plane_y;
            state_.scissors_z = cz + dz * t;
            if (fire) state_.scissors_firing = true;
        }
    }
}

void DxrViewer::resizeSwapChainIfNeeded(const Dx12Context& dx12) {
    if (pending_width_ == 0 || pending_height_ == 0) return;

    waitForFrame(dx12);
    width_ = pending_width_;
    height_ = pending_height_;
    pending_width_ = 0;
    pending_height_ = 0;

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        back_buffers_[i].Reset();
    }
    checkHr(swap_chain_->ResizeBuffers(kFrameCount, width_, height_, DXGI_FORMAT_R8G8B8A8_UNORM, 0),
            "ResizeBuffers");
    frame_index_ = swap_chain_->GetCurrentBackBufferIndex();

    D3D12_CPU_DESCRIPTOR_HANDLE rtv_h = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        checkHr(swap_chain_->GetBuffer(i, IID_PPV_ARGS(&back_buffers_[i])), "GetBufferResize");
        dx12.device()->CreateRenderTargetView(back_buffers_[i].Get(), nullptr, rtv_h);
        rtv_h.ptr += rtv_inc_;
    }

    accum_tex_.Reset();
    output_tex_.Reset();
    auto makeTex2D = [&](DXGI_FORMAT fmt, Microsoft::WRL::ComPtr<ID3D12Resource>& out) {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        hp.CreationNodeMask = 1; hp.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = width_; rd.Height = height_;
        rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = fmt; rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        checkHr(dx12.device()->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&out)), "CreateTex2DResize");
    };
    makeTex2D(DXGI_FORMAT_R32G32B32A32_FLOAT, accum_tex_);
    makeTex2D(DXGI_FORMAT_R8G8B8A8_UNORM, output_tex_);

    // Update UAV descriptors at slots 10 and 11 in srv_uav_heap_
    D3D12_CPU_DESCRIPTOR_HANDLE h = srv_uav_heap_->GetCPUDescriptorHandleForHeapStart();
    h.ptr += 10ULL * imgui_srv_inc_;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav0{};
    uav0.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    uav0.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
    dx12.device()->CreateUnorderedAccessView(accum_tex_.Get(), nullptr, &uav0, h);
    h.ptr += imgui_srv_inc_;
    D3D12_UNORDERED_ACCESS_VIEW_DESC uav1{};
    uav1.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    uav1.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    dx12.device()->CreateUnorderedAccessView(output_tex_.Get(), nullptr, &uav1, h);

    state_.camera_moved = true;
}

void DxrViewer::renderFrame(const Dx12Context& dx12,
                            ZeroCopyRtScene& rt_scene,
                            cudaStream_t cuda_stream,
                            bool scene_moved,
                            bool force_blas_rebuild) {
    resizeSwapChainIfNeeded(dx12);

    // Build ImGui control panel frame
    ImGui_ImplDX12_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();

    ImGui::SetNextWindowPos(ImVec2(14, 14), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(430, 740), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Lolium perenne Cellular & DXR Lab")) {
        const int sim_day = static_cast<int>(state_.stat_sim_hours / 24.0) + 1;
        const double hr_in_day = std::fmod(state_.stat_sim_hours, 24.0);
        const int sim_hr = static_cast<int>(hr_in_day);
        const int sim_min = static_cast<int>((hr_in_day - sim_hr) * 60.0);

        // Top compact status bar
        ImGui::Text("CUDA + DXR 1.1 (%dx GI) | %.1f FPS | %ux%u",
                    state_.gfx_gi_samples, ImGui::GetIO().Framerate, width_, height_);
        ImGui::TextColored(ImVec4(0.65f, 0.90f, 1.0f, 1.0f),
                           "Sim Clock: Day %d, %02d:%02d   |   Speed: %.0fx",
                           sim_day, sim_hr, sim_min, state_.time_scale);
        ImGui::Separator();

        // 1. Human-Readable Lawn Health & Care (top) + Collapsible Biophysical Lab Telemetry
        if (ImGui::CollapsingHeader("Lawn Health & Care", ImGuiTreeNodeFlags_DefaultOpen)) {
            const float hp = state_.stat_mean_health * 100.0f;
            const char* health_label = (state_.stat_active_blades == 0) ? "No Living Grass"
                                     : (hp >= 75.0f) ? "Healthy"
                                     : (hp >= 40.0f) ? "Stressed" : "Dying";
            const ImVec4 hlth_col = (state_.stat_active_blades == 0 || hp < 40.0f) ? ImVec4(0.95f, 0.30f, 0.25f, 1.0f)
                                  : (hp >= 75.0f) ? ImVec4(0.45f, 0.95f, 0.45f, 1.0f)
                                                  : ImVec4(0.95f, 0.80f, 0.25f, 1.0f);

            const char* hydro_label = (state_.stat_soil_o2_pct < 5.0f)       ? "Waterlogged (Low O2)"
                                    : (state_.stat_crown_psi_mpa < -1.2f)    ? "Drought Stress"
                                    : (state_.stat_crown_psi_mpa < -0.5f)    ? "Getting Dry"
                                                                             : "Well Watered";
            const ImVec4 hydro_col = (state_.stat_soil_o2_pct < 5.0f || state_.stat_crown_psi_mpa < -1.2f)
                                     ? ImVec4(0.95f, 0.35f, 0.25f, 1.0f)
                                     : (state_.stat_crown_psi_mpa < -0.5f)
                                     ? ImVec4(0.95f, 0.80f, 0.25f, 1.0f)
                                     : ImVec4(0.45f, 0.90f, 0.95f, 1.0f);

            const char* light_label = (state_.sunlight < 0.15f)        ? "Dark / Night"
                                    : (state_.stat_basal_r_fr < 0.35f) ? "Crowded / Shaded"
                                                                       : "Good Light";

            const char* care_tip = "Conditions optimal.";
            ImVec4 tip_col = ImVec4(0.65f, 0.92f, 0.65f, 1.0f);
            if (state_.stat_active_blades == 0) {
                care_tip = "Lawn is bare: use Scatter Seeds or Reset Full Lawn.";
                tip_col = ImVec4(0.95f, 0.75f, 0.35f, 1.0f);
            } else if (state_.stat_soil_o2_pct < 5.0f) {
                care_tip = "Soil waterlogged: lower Rainfall so roots can breathe.";
                tip_col = ImVec4(0.95f, 0.45f, 0.35f, 1.0f);
            } else if (state_.stat_crown_psi_mpa < -1.0f) {
                care_tip = "Dry turf: increase Rainfall or use Pour Water.";
                tip_col = ImVec4(0.95f, 0.75f, 0.35f, 1.0f);
            } else if (state_.stat_soil_ph < 5.5f) {
                care_tip = "Acidic soil (Al3+ toxicity): click Apply Lime to restore roots.";
                tip_col = ImVec4(0.95f, 0.55f, 0.35f, 1.0f);
            } else if (state_.stat_soil_ph > 7.6f) {
                care_tip = "Alkaline soil (P lockout): lower Soil pH toward 6.5.";
                tip_col = ImVec4(0.95f, 0.75f, 0.35f, 1.0f);
            } else if (state_.stat_p_status < 0.45f) {
                care_tip = "Phosphorus deficiency (purpling): click Apply N-P-K.";
                tip_col = ImVec4(0.85f, 0.55f, 0.95f, 1.0f);
            } else if (state_.stat_k_status < 0.45f) {
                care_tip = "Potassium deficiency (tip scorch): click Apply N-P-K.";
                tip_col = ImVec4(0.95f, 0.75f, 0.35f, 1.0f);
            } else if (state_.air_temp_c > 35.0f) {
                care_tip = "Heat stress (>35 C): lower Air Temp to prevent die-off.";
                tip_col = ImVec4(0.95f, 0.45f, 0.35f, 1.0f);
            } else if (state_.stat_frost_mm > 0.05f || state_.stat_leaf_temp_c < -2.0f) {
                care_tip = "Frost/rime on leaves: raise Air Temp or Sunlight.";
                tip_col = ImVec4(0.65f, 0.85f, 1.0f, 1.0f);
            } else if (state_.stat_mean_wsc < 0.15f) {
                care_tip = "Low energy reserves: give Sunlight (PAR) and stop mowing.";
                tip_col = ImVec4(0.95f, 0.80f, 0.35f, 1.0f);
            } else if (state_.stat_basal_r_fr < 0.35f) {
                care_tip = "Dense canopy shade: mow or trim to encourage new tillers.";
                tip_col = ImVec4(0.95f, 0.88f, 0.45f, 1.0f);
            }

            if (ImGui::BeginTable("##care_summary", 2, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_PadOuterX)) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextColored(hlth_col, "Status: %s (%.0f%%)", health_label, hp);
                ImGui::TableSetColumnIndex(1);
                ImGui::TextColored(hydro_col, "Water: %s", hydro_label);

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::Text("Turf: %u Living | %u Dead", state_.stat_active_blades, state_.stat_dead_blades);
                ImGui::TableSetColumnIndex(1);
                ImGui::Text("Light: %s (%.1f cm)", light_label, state_.stat_mean_height_cm);
                ImGui::EndTable();
            }
            ImGui::TextColored(tip_col, "Care: %s", care_tip);

            if (ImGui::TreeNode("Advanced Biophysical Telemetry")) {
                if (ImGui::BeginTable("##telemetry", 2, ImGuiTableFlags_SizingStretchSame | ImGuiTableFlags_PadOuterX)) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::Text("Living Cells: %u", state_.stat_grass_cells);
                    ImGui::TableSetColumnIndex(1);
                    ImGui::Text("Litter Cells: %u", state_.stat_litter_cells);

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::Text("WSC Fructan: %.2f", state_.stat_mean_wsc);
                    helpMarker("Water-Soluble Carbohydrate reserve in the basal sheath. Fuels nocturnal respiration and post-mow regrowth.");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::Text("Basal R:FR: %.2f", state_.stat_basal_r_fr);
                    helpMarker("660/730 nm Red-to-Far-Red light ratio at soil level. Above 0.42 unlocks dormant tiller buds.");

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::Text("Crown Psi: %.3f MPa", state_.stat_crown_psi_mpa);
                    helpMarker("Xylem water potential at the crown. Below -1.5 MPa causes severe wilting and xylem cavitation (P50 = -2.0 MPa).");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::Text("Soil O2: %.1f%%", state_.stat_soil_o2_pct);
                    helpMarker("Root-zone oxygen concentration (ambient air = 20.5%). Below 5% triggers root hypoxia.");

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::Text("Root Nodes: %u", state_.stat_root_nodes);
                    ImGui::TableSetColumnIndex(1);
                    ImGui::Text("Nitrate N: %.1e", state_.stat_nitrate_uptake);
                    helpMarker("Root nitrate uptake rate feeding chlorophyll synthesis and Rubisco.");
                    ImGui::EndTable();
                }
                ImGui::TreePop();
            }
        }

        // 2. Time & Weather Controls
        if (ImGui::CollapsingHeader("Time & Weather", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::PushItemWidth(210.0f);

            ImGui::AlignTextToFramePadding();
            ImGui::Text("Speed Presets:");
            helpMarker("1x Real = true wall-clock physical speed (~1.7 mm/hr growth). Use 1h/s to 1d/s for multi-day time-lapse while wind sway stays smooth.");
            if (ImGui::Button("1x Real", ImVec2(68, 0))) state_.time_scale = 1.0f;
            ImGui::SameLine();
            if (ImGui::Button("60x", ImVec2(52, 0))) state_.time_scale = 60.0f;
            ImGui::SameLine();
            if (ImGui::Button("1h/s", ImVec2(56, 0))) state_.time_scale = 3600.0f;
            ImGui::SameLine();
            if (ImGui::Button("6h/s", ImVec2(56, 0))) state_.time_scale = 21600.0f;
            ImGui::SameLine();
            if (ImGui::Button("1d/s", ImVec2(56, 0))) state_.time_scale = 86400.0f;
            ImGui::SameLine();
            if (ImGui::Button(state_.paused ? "Resume" : "Pause", ImVec2(68, 0))) {
                state_.paused = !state_.paused;
            }

            ImGui::SliderFloat("Sim Speed", &state_.time_scale, 1.0f, 86400.0f, "%.0fx", ImGuiSliderFlags_Logarithmic);
            helpMarker("Biological simulation speed multiplier (1x real-time up to 1 day/sec).");
            ImGui::Checkbox("24h Diurnal Cycle", &state_.diurnal_cycle);
            helpMarker("Automatically advances Time of Day and modulates PAR sunlight across a 24-hour cycle.");
            if (ImGui::SliderFloat("Time of Day", &state_.time_of_day_hr, 0.0f, 24.0f, "%.1f h")) {
                // Scrubbing Time of Day directly updates viewing sun azimuth & elevation even when auto-cycle is off
                const float sun_ang = (state_.time_of_day_hr - 6.0f) * (3.14159265f / 12.0f);
                state_.gfx_sun_azimuth = -1.6f + (state_.time_of_day_hr / 24.0f) * 6.2831853f;
                state_.gfx_sun_elevation = std::clamp(0.15f + 1.25f * std::max(0.0f, std::sin(sun_ang)), 0.15f, 1.45f);
                state_.camera_moved = true;
            }
            helpMarker("Scrub solar time of day (0-24h) for sunrise, midday, golden hour, or night viewing.");

            ImGui::Spacing();
            ImGui::Text("Weather Presets:");
            helpMarker("Drought genuinely dries the 3D Richards loam over days via evaporation and root uptake (no fake overrides).");
            if (ImGui::Button("Spring Normal", ImVec2(118, 0))) {
                state_.rain_mm_hr = 0.0f; state_.evap_mm_hr = 0.12f; state_.air_temp_c = 20.0f;
                state_.vpd_kpa = 0.9f; state_.sunlight = 1.0f; state_.drought_mode = false;
            }
            ImGui::SameLine();
            if (ImGui::Button("Heavy Storm", ImVec2(118, 0))) {
                state_.rain_mm_hr = 35.0f; state_.evap_mm_hr = 0.0f; state_.air_temp_c = 17.0f;
                state_.vpd_kpa = 0.25f; state_.sunlight = 0.65f; state_.drought_mode = false;
            }
            ImGui::SameLine();
            if (ImGui::Button("Hot Drought", ImVec2(118, 0))) {
                state_.rain_mm_hr = 0.0f; state_.evap_mm_hr = 4.0f; state_.air_temp_c = 32.0f;
                state_.vpd_kpa = 4.5f; state_.sunlight = 1.35f; state_.drought_mode = true;
            }
            if (ImGui::Button("Morning Dew", ImVec2(118, 0))) {
                state_.rain_mm_hr = 0.0f; state_.evap_mm_hr = 0.02f; state_.air_temp_c = 9.0f;
                state_.vpd_kpa = 0.04f; state_.sunlight = 0.0f; state_.wind_strength = 0.0f;
                state_.drought_mode = false; state_.paused = false; state_.time_scale = 3600.0f;
            }
            ImGui::SameLine();
            if (ImGui::Button("Frosty Dawn", ImVec2(118, 0))) {
                state_.rain_mm_hr = 0.0f; state_.evap_mm_hr = 0.0f; state_.air_temp_c = 1.0f;
                state_.vpd_kpa = 0.03f; state_.sunlight = 0.0f; state_.wind_strength = 0.0f;
                state_.drought_mode = false; state_.paused = false; state_.time_scale = 3600.0f;
            }
            ImGui::SameLine();
            if (ImGui::Button("Spring Flowering", ImVec2(118, 0))) {
                state_.rain_mm_hr = 0.0f; state_.evap_mm_hr = 0.12f; state_.air_temp_c = 19.0f;
                state_.vpd_kpa = 0.80f; state_.sunlight = 1.25f; state_.wind_strength = 0.45f;
                state_.drought_mode = false; state_.paused = false; state_.time_scale = 21600.0f;
                state_.vernalize_value = 1.0f; state_.request_vernalize = true;
            }
            if (ImGui::Button("Honami Gusts", ImVec2(118, 0))) {
                state_.rain_mm_hr = 0.0f; state_.air_temp_c = 18.0f; state_.vpd_kpa = 0.9f;
                state_.sunlight = 1.15f; state_.wind_strength = 2.0f;
                state_.drought_mode = false; state_.paused = false; state_.time_scale = 1.0f;
            }

            ImGui::SliderFloat("Rainfall (mm/hr)", &state_.rain_mm_hr, 0.0f, 60.0f, "%.1f");
            helpMarker("Topsoil infiltration flux. Above loam K_sat (~10.4 mm/hr) saturates soil pores and triggers waterlogging hypoxia.");
            ImGui::SliderFloat("Wind Breeze", &state_.wind_strength, 0.0f, 2.5f, "%.2f");
            helpMarker("Aerodynamic gust load driving Kelvin-Helmholtz Honami wind waves in real time.");
            ImGui::SliderFloat("Sunlight (PAR)", &state_.sunlight, 0.0f, 1.8f, "%.2f");
            helpMarker("Photosynthetically Active Radiation driving Farquhar C3 carbon fixation.");
            {
                // Magnus saturation vapor pressure (kPa) for bidirectional Humidity (RH%) <-> VPD coupling.
                // Dragging Air Temp preserves the user's chosen RH% and updates VPD physically!
                auto esFromT = [](float t_c) {
                    return 0.61078f * std::exp((17.27f * t_c) / (t_c + 237.3f));
                };
                const float es_before = esFromT(state_.air_temp_c);
                float rh_pct = std::clamp((1.0f - state_.vpd_kpa / std::max(es_before, 0.05f)) * 100.0f, 2.0f, 100.0f);
                if (ImGui::SliderFloat("Air Temp (C)", &state_.air_temp_c, -15.0f, 45.0f, "%.1f C")) {
                    const float es_after = esFromT(state_.air_temp_c);
                    state_.vpd_kpa = std::clamp(es_after * (1.0f - rh_pct * 0.01f), 0.02f, 6.0f);
                }
                helpMarker("Lolium base growth temp = 4.9 C. Heat stress begins >35 C; LT50 winterkill < -6 C.");
                if (ImGui::SliderFloat("Humidity (RH)", &rh_pct, 2.0f, 100.0f, "%.0f%%")) {
                    const float es_now = esFromT(state_.air_temp_c);
                    state_.vpd_kpa = std::clamp(es_now * (1.0f - rh_pct * 0.01f), 0.02f, 6.0f);
                }
                helpMarker("Relative humidity (%). Automatically coupled to Vapor Pressure Deficit (VPD) via Magnus saturation vapor pressure at current Air Temp.");
            }
            ImGui::SliderFloat("Air Dryness (VPD)", &state_.vpd_kpa, 0.02f, 6.0f, "%.2f kPa");
            helpMarker("Vapor Pressure Deficit. Drives transpiration pull, dew point, and Medlyn stomatal closure.");
            ImGui::PopItemWidth();
        }

        // 3. Turf, Soil & Mowing Tools
        if (ImGui::CollapsingHeader("Turf, Soil & Mowing", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::PushItemWidth(210.0f);

            ImGui::Text("Interactive Tools (Left-Drag: Tool | Right-Drag: Orbit):");
            helpMarker("Right-click drag always orbits the camera. Left-click/drag uses the active tool: Touch Grass (physically brush & part blades with elastic spring-back), Scissors (snip), Dig / Scoop (carve crater & uproot), Trample (footprint & crease), Pour Water (puddles), Scatter Seeds (sow new seedlings).");
            if (ImGui::RadioButton("Touch Grass", state_.tool_mode == 0)) state_.tool_mode = 0;
            ImGui::SameLine(115.0f);
            if (ImGui::RadioButton("Scissors", state_.tool_mode == 1)) state_.tool_mode = 1;
            ImGui::SameLine(235.0f);
            if (ImGui::RadioButton("Dig / Scoop", state_.tool_mode == 2)) state_.tool_mode = 2;

            if (ImGui::RadioButton("Trample", state_.tool_mode == 3)) state_.tool_mode = 3;
            ImGui::SameLine(115.0f);
            if (ImGui::RadioButton("Pour Water", state_.tool_mode == 4)) state_.tool_mode = 4;
            ImGui::SameLine(235.0f);
            if (ImGui::RadioButton("Scatter Seeds", state_.tool_mode == 5)) state_.tool_mode = 5;

            {
                float r_cm = state_.scissors_radius * 100.0f;
                const float max_r_cm = state_.fp_mode ? 15.0f : 6.0f;
                if (ImGui::SliderFloat("Tool Radius", &r_cm, 0.8f, max_r_cm, "%.1f cm")) {
                    state_.scissors_radius = r_cm * 0.01f;
                }
                helpMarker("Radius of the active hand/touch brush, scissors, shovel, trample footprint, water stream, or seed brush.");
            }

            const char* soil_types[] = {"Organic Loam (20% clay)", "Quartz Sand (5% clay)", "Heavy Clay (45% clay)"};
            if (ImGui::Combo("Soil Texture", &state_.soil_type, soil_types, 3)) {
                state_.soil_type_changed = true;
                state_.camera_moved = true;
            }
            helpMarker("Switches van Genuchten hydrology, Johansen thermal conductivity, RothC clay humus retention, and live procedural grain textures.");

            ImGui::Text("Soil Chem: pH %.2f | P %.0f%% | K %.0f%% | AMF %.0f%%",
                        state_.stat_soil_ph, state_.stat_p_status * 100.0f,
                        state_.stat_k_status * 100.0f, state_.stat_amf_pct);
            if (ImGui::SliderFloat("Soil pH", &state_.target_soil_ph, 4.0f, 8.5f, "%.2f")) {
                state_.request_soil_chem = true;
            }
            helpMarker("Optimal Lolium pH = 6.0-7.0. Below 5.5 triggers Al3+ root toxicity & P fixation; above 7.5 precipitates P.");
            if (ImGui::Button("Acidic pH 4.8", ImVec2(118, 0))) {
                state_.target_soil_ph = 4.8f; state_.request_soil_chem = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Apply Lime", ImVec2(118, 0))) {
                state_.request_apply_lime = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Apply N-P-K", ImVec2(118, 0))) {
                state_.request_apply_npk = true;
            }
            if (ImGui::Button("Deplete P (Purple)", ImVec2(178, 0))) {
                state_.target_soil_p = 0.08f; state_.target_soil_k = 1.0f; state_.request_soil_chem = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Deplete K (Scorch)", ImVec2(178, 0))) {
                state_.target_soil_p = 1.0f; state_.target_soil_k = 0.08f; state_.request_soil_chem = true;
            }

            const char* cultivar_names[] = {
                "Diploid Turf (2x, fine dense sod)",
                "Tetraploid Forage (4x, broad upright)",
                "Prostrate Turf (2x, wear/low-mow)"
            };
            if (ImGui::Combo("Cultivar", &state_.cultivar, cultivar_names, 3)) {
                state_.request_reseed = true;
            }
            helpMarker("Switches Lolium perenne ploidy & growth habit: blade width, elongation rate, osmotic buffering, and prostrate vs. erect lean.");
            ImGui::Checkbox("Epichloe Endophyte", &state_.enable_epichloe_endophyte);
            helpMarker("Systemic fungal endophyte living in leaf sheaths: boosts drought & heat tolerance (+2.2 C) at a small WSC carbon cost.");

            if (state_.fp_mode) {
                ImGui::SliderFloat("Plot Size (FP)", &state_.fp_plot_m, 1.00f, 8.00f, "%.2f m");
                if (ImGui::IsItemDeactivatedAfterEdit()) {
                    state_.plot_size_changed = true;
                }
                helpMarker("Physical width & length of the First-Person meadow (1.0 m to 8.0 m). Applies on release.");
            } else {
                float cm = state_.orbit_plot_m * 100.0f;
                if (ImGui::SliderFloat("Plot Size", &cm, 15.0f, 100.0f, "%.0f cm")) {
                    state_.orbit_plot_m = cm * 0.01f;
                }
                if (ImGui::IsItemDeactivatedAfterEdit()) {
                    state_.plot_size_changed = true;
                }
                helpMarker("Physical width & length of the 3D soil cube (15 cm to 100 cm). Applies on release.");
            }

            ImGui::SliderInt("Max Blade Pool", &state_.max_blade_pool, 1024, 65535, "%d");
            if (ImGui::IsItemDeactivatedAfterEdit()) {
                state_.blade_pool_changed = true;
            }
            helpMarker("Total GPU blade capacity (1,024 to 65,535) for initial turf, Scatter Seeds, and tillering. Applies on release.");

            ImGui::SliderFloat("Turf Density", &state_.turf_density_pct, 5.0f, 92.0f, "%.0f%%");
            if (ImGui::IsItemDeactivatedAfterEdit()) {
                state_.request_reseed = true;
            }
            helpMarker("Percentage of Max Blade Pool filled at reset (carries over between Orbit & First-Person; remaining slots stay free for Scatter Seeds & tillering).");

            if (ImGui::SliderFloat("Cutaway Slice", &state_.cutaway_z, 0.20f, 1.0f, "%.2f")) {
                state_.camera_moved = true;
            }
            helpMarker("Slices the front of the 3D soil block to expose the live Richards wetting front and fibrous root network.");

            const float min_mow = state_.soil_top_y + 0.005f;
            const float max_mow = state_.soil_top_y + 0.080f;
            state_.mow_height_m = std::min(max_mow, std::max(min_mow, state_.mow_height_m));
            float mow_cm = (state_.mow_height_m - state_.soil_top_y) * 100.0f;
            if (ImGui::SliderFloat("Mow Height", &mow_cm, 0.5f, 8.0f, "%.1f cm")) {
                state_.mow_height_m = state_.soil_top_y + mow_cm * 0.01f;
            }
            helpMarker("Deck cut height above the soil surface (0.5 cm to 8.0 cm).");

            if (ImGui::Button("Mow Lawn (Fall & Rot)", ImVec2(195, 0))) {
                state_.request_mow = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset Full Lawn", ImVec2(165, 0))) {
                state_.request_reseed = true;
            }
            ImGui::PopItemWidth();
        }

        // 4. Graphics, Camera & Ray Tracing Fidelity
        if (ImGui::CollapsingHeader("Graphics & Ray Tracing", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::PushItemWidth(210.0f);

            ImGui::Text("Camera Mode & Presets:");
            if (ImGui::Checkbox("First-Person Meadow (WASD + C Crouch)", &state_.fp_mode)) {
                state_.fp_mode_changed = true;
                state_.camera_moved = true;
            }
            helpMarker("Walk around a 7x7 DXR hardware-instanced meadow at eye height! Walking across the hero plot stamps real physical footprints into the dirt and creases grass blades.");
            if (ImGui::Button("Overview", ImVec2(118, 0))) {
                state_.cam_yaw = 0.55f; state_.cam_pitch = 0.32f; state_.cam_distance = 0.34f;
                state_.target_x = 0.10f; state_.target_y = 0.11f; state_.target_z = 0.10f; state_.camera_moved = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Cutaway Roots", ImVec2(118, 0))) {
                state_.cam_yaw = 0.15f; state_.cam_pitch = 0.08f; state_.cam_distance = 0.24f;
                state_.target_x = 0.10f; state_.target_y = 0.08f; state_.target_z = 0.12f; state_.camera_moved = true;
            }
            ImGui::SameLine();
            if (ImGui::Button("Microscope", ImVec2(118, 0))) {
                state_.cam_yaw = 0.45f; state_.cam_pitch = 0.22f; state_.cam_distance = 0.08f;
                state_.target_x = 0.10f; state_.target_y = 0.132f; state_.target_z = 0.10f; state_.camera_moved = true;
            }

            if (ImGui::SliderFloat("Viewing Exposure", &state_.gfx_exposure, 0.40f, 3.00f, "%.2f")) state_.camera_moved = true;
            helpMarker("Artificial viewing exposure / brightness (ACES filmic). Brighten dark night frost or deep craters without changing plant PAR.");
            if (ImGui::SliderFloat("Leaf Translucency", &state_.gfx_sss_strength, 0.00f, 1.50f, "%.2f")) state_.camera_moved = true;
            helpMarker("Backlit chlorophyll subsurface scattering glow through thin grass blades.");
            if (ImGui::SliderInt("RT GI Samples", &state_.gfx_gi_samples, 1, 4, "%dx Bounce")) state_.camera_moved = true;
            helpMarker("Number of 2nd-bounce hardware ray-traced indirect GI rays per pixel on RT Cores.");

            if (!state_.diurnal_cycle) {
                if (ImGui::SliderFloat("Sun Azimuth", &state_.gfx_sun_azimuth, -3.14f, 3.14f, "%.2f rad")) state_.camera_moved = true;
                helpMarker("Manual viewing sun compass angle (independent of plant PAR).");
                if (ImGui::SliderFloat("Sun Elevation", &state_.gfx_sun_elevation, 0.15f, 1.45f, "%.2f rad")) state_.camera_moved = true;
                helpMarker("Manual viewing sun height above horizon (low = golden hour, high = midday).");
            }

            const char* backdrops[] = {"Natural Outdoor Ground", "Neutral Lab Studio"};
            if (ImGui::Combo("Backdrop", &state_.gfx_backdrop, backdrops, 2)) state_.camera_moved = true;
            helpMarker("Switch between natural outdoor meadow ground and a neutral studio plinth.");

            const char* overlays[] = {"Photorealistic", "Turgor Pressure", "Nitrogen & Chlorophyll", "Xylem Embolism & Litter"};
            int ov = static_cast<int>(state_.overlay_mode);
            if (ImGui::Combo("Microscope View", &ov, overlays, 4)) {
                state_.overlay_mode = static_cast<uint32_t>(ov);
                state_.camera_moved = true;
            }
            helpMarker("Switch between photorealistic DXR shading and false-color cellular biophysics diagnostics.");
            ImGui::PopItemWidth();
        }
    }
    ImGui::End();
    ImGui::Render();

    if (state_.camera_moved) {
        accum_count_ = 0;
        state_.camera_moved = false;
    } else if (scene_moved) {
        accum_count_ = 3;
    }
    ++accum_count_;
    ++frame_seed_;

    float cx = 0.0f, cy_pos = 0.0f, cz = 0.0f;
    float fx = 0.0f, fy = 0.0f, fz = 1.0f;
    if (state_.fp_mode) {
        const float bob = std::sin(state_.fp_stride_accum * 10.5f) * 0.008f;
        cx = state_.fp_x;
        cy_pos = state_.fp_y + bob;
        cz = state_.fp_z;
        const float cp = std::cos(state_.fp_pitch);
        fx = cp * std::sin(state_.fp_yaw);
        fy = std::sin(state_.fp_pitch);
        fz = cp * std::cos(state_.fp_yaw);
    } else {
        const float cp = std::cos(state_.cam_pitch);
        const float sp = std::sin(state_.cam_pitch);
        const float cy = std::cos(state_.cam_yaw);
        const float sy = std::sin(state_.cam_yaw);

        cx = state_.target_x + state_.cam_distance * cp * sy;
        cy_pos = state_.target_y + state_.cam_distance * sp;
        cz = state_.target_z + state_.cam_distance * cp * cy;

        fx = state_.target_x - cx; fy = state_.target_y - cy_pos; fz = state_.target_z - cz;
        const float flen = std::sqrt(fx*fx + fy*fy + fz*fz + 1e-12f);
        fx /= flen; fy /= flen; fz /= flen;
    }

    float rx = -fz, ry = 0.0f, rz = fx;
    const float rlen = std::sqrt(rx*rx + rz*rz + 1e-12f);
    rx /= rlen; rz /= rlen;

    const float ux = ry * fz - rz * fy;
    const float uy = rz * fx - rx * fz;
    const float uz = rx * fy - ry * fx;

    FrameConstants fc{};
    fc.cam_pos[0] = cx; fc.cam_pos[1] = cy_pos; fc.cam_pos[2] = cz; fc.cam_pos[3] = 0.48f;
    fc.cam_right[0] = rx; fc.cam_right[1] = ry; fc.cam_right[2] = rz;
    fc.cam_right[3] = static_cast<float>(width_) / static_cast<float>(height_);
    fc.cam_up[0] = ux; fc.cam_up[1] = uy; fc.cam_up[2] = uz; fc.cam_up[3] = static_cast<float>(accum_count_);
    fc.cam_forward[0] = fx; fc.cam_forward[1] = fy; fc.cam_forward[2] = fz;
    fc.cam_forward[3] = 1.0f / static_cast<float>(std::min<uint32_t>(accum_count_, 64u));
    if (state_.diurnal_cycle) {
        const float sun_ang = (state_.time_of_day_hr - 6.0f) * (3.14159265f / 12.0f);
        const float sy_sun = std::sin(sun_ang);
        const float sx_sun = std::cos(sun_ang) * 0.85f;
        fc.sun_dir[0] = sx_sun;
        fc.sun_dir[1] = std::max(0.08f, sy_sun);
        fc.sun_dir[2] = -0.42f;
        fc.sun_dir[3] = std::max(0.04f, sy_sun * 1.15f);
    } else {
        const float ce = std::cos(state_.gfx_sun_elevation);
        fc.sun_dir[0] = ce * std::sin(state_.gfx_sun_azimuth);
        fc.sun_dir[1] = std::sin(state_.gfx_sun_elevation);
        fc.sun_dir[2] = -ce * std::cos(state_.gfx_sun_azimuth);
        fc.sun_dir[3] = state_.sunlight;
    }
    fc.width = width_;
    fc.height = height_;
    fc.overlay_mode = state_.overlay_mode;
    fc.frame_seed = frame_seed_;
    fc.gfx_params[0] = state_.gfx_exposure;
    fc.gfx_params[1] = state_.gfx_sss_strength;
    fc.gfx_params[2] = static_cast<float>(state_.gfx_gi_samples);
    fc.gfx_params[3] = static_cast<float>(state_.gfx_backdrop);
    fc.weather_params[0] = state_.rain_mm_hr;
    fc.weather_params[1] = state_.wind_strength;
    fc.weather_params[2] = 0.0f;
    fc.weather_params[3] = state_.weather_time_s;
    fc.tool_cursor[0] = state_.scissors_x;
    fc.tool_cursor[1] = state_.scissors_y;
    fc.tool_cursor[2] = state_.scissors_z;
    fc.tool_cursor[3] = state_.scissors_radius;
    fc.fp_params[0] = state_.fp_mode ? 1.0f : 0.0f;
    fc.fp_params[1] = static_cast<float>(state_.tool_mode);
    fc.fp_params[2] = state_.soil_top_y;
    fc.fp_params[3] = 0.0f;

    void* mapped = nullptr;
    checkHr(cb_upload_->Map(0, nullptr, &mapped), "Map CB");
    std::memcpy(mapped, &fc, sizeof(fc));
    cb_upload_->Unmap(0, nullptr);

    checkHr(cmd_allocs_[frame_index_]->Reset(), "AllocReset");
    checkHr(cmd_list_->Reset(cmd_allocs_[frame_index_].Get(), pso_.Get()), "CmdReset");

    state_.stat_fps = ImGui::GetIO().Framerate;
    // 1. Zero-copy GPU-GPU sync + DXR 1.1 BLAS refit (or clean full rebuild on mow/scissors/batched mitosis)
    rt_scene.syncAndUpdateAccelerationStructures(dx12, cmd_list_.Get(), cuda_stream, force_blas_rebuild);

    // 1.5. Update GPU-generated live procedural textures (soil & Lolium blade micro-anatomy)
    updateProceduralTextures(cmd_list_.Get());

    // 2. Dispatch DXR 1.1 RayQuery Compute Shader
    ID3D12DescriptorHeap* heaps[] = {srv_uav_heap_.Get()};
    cmd_list_->SetDescriptorHeaps(1, heaps);
    cmd_list_->SetComputeRootSignature(root_sig_.Get());
    cmd_list_->SetComputeRootConstantBufferView(0, cb_upload_->GetGPUVirtualAddress());

    D3D12_GPU_DESCRIPTOR_HANDLE gpu_h = srv_uav_heap_->GetGPUDescriptorHandleForHeapStart();
    cmd_list_->SetComputeRootDescriptorTable(1, gpu_h);
    gpu_h.ptr += 10ULL * imgui_srv_inc_;
    cmd_list_->SetComputeRootDescriptorTable(2, gpu_h);

    cmd_list_->Dispatch((width_ + 7) / 8, (height_ + 7) / 8, 1);

    // 3. Copy ray-traced output texture to SwapChain backbuffer
    D3D12_RESOURCE_BARRIER pre_copy[2]{};
    pre_copy[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    pre_copy[0].Transition.pResource = output_tex_.Get();
    pre_copy[0].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    pre_copy[0].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
    pre_copy[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    pre_copy[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    pre_copy[1].Transition.pResource = back_buffers_[frame_index_].Get();
    pre_copy[1].Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    pre_copy[1].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
    pre_copy[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd_list_->ResourceBarrier(2, pre_copy);

    cmd_list_->CopyResource(back_buffers_[frame_index_].Get(), output_tex_.Get());

    // 4. Transition backbuffer -> RENDER_TARGET and render Dear ImGui overlay
    D3D12_RESOURCE_BARRIER to_rt[2]{};
    to_rt[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    to_rt[0].Transition.pResource = output_tex_.Get();
    to_rt[0].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
    to_rt[0].Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    to_rt[0].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

    to_rt[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    to_rt[1].Transition.pResource = back_buffers_[frame_index_].Get();
    to_rt[1].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    to_rt[1].Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    to_rt[1].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd_list_->ResourceBarrier(2, to_rt);

    D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtv_heap_->GetCPUDescriptorHandleForHeapStart();
    rtv.ptr += static_cast<SIZE_T>(frame_index_) * rtv_inc_;
    cmd_list_->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

    ID3D12DescriptorHeap* imgui_heaps[] = {imgui_srv_heap_.Get()};
    cmd_list_->SetDescriptorHeaps(1, imgui_heaps);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cmd_list_.Get());

    const bool do_capture = state_.request_screenshot;
    const uint32_t row_pitch = (width_ * 4u + 255u) & ~255u;
    if (do_capture) {
        const size_t needed = static_cast<size_t>(row_pitch) * height_;
        if (!readback_buf_ || readback_bytes_ < needed) {
            D3D12_HEAP_PROPERTIES rhp{};
            rhp.Type = D3D12_HEAP_TYPE_READBACK;
            D3D12_RESOURCE_DESC rrd{};
            rrd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            rrd.Width = needed;
            rrd.Height = 1;
            rrd.DepthOrArraySize = 1;
            rrd.MipLevels = 1;
            rrd.Format = DXGI_FORMAT_UNKNOWN;
            rrd.SampleDesc.Count = 1;
            rrd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            checkHr(dx12.device()->CreateCommittedResource(&rhp, D3D12_HEAP_FLAG_NONE, &rrd,
                    D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback_buf_)), "CreateReadback");
            readback_bytes_ = needed;
        }
        D3D12_RESOURCE_BARRIER to_copy{};
        to_copy.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        to_copy.Transition.pResource = back_buffers_[frame_index_].Get();
        to_copy.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        to_copy.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        to_copy.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd_list_->ResourceBarrier(1, &to_copy);

        D3D12_TEXTURE_COPY_LOCATION src_loc{}, dst_loc{};
        src_loc.pResource = back_buffers_[frame_index_].Get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src_loc.SubresourceIndex = 0;
        dst_loc.pResource = readback_buf_.Get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst_loc.PlacedFootprint.Offset = 0;
        dst_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        dst_loc.PlacedFootprint.Footprint.Width = width_;
        dst_loc.PlacedFootprint.Footprint.Height = height_;
        dst_loc.PlacedFootprint.Footprint.Depth = 1;
        dst_loc.PlacedFootprint.Footprint.RowPitch = row_pitch;
        cmd_list_->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);

        D3D12_RESOURCE_BARRIER to_present{};
        to_present.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        to_present.Transition.pResource = back_buffers_[frame_index_].Get();
        to_present.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        to_present.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
        to_present.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd_list_->ResourceBarrier(1, &to_present);
    } else {
        D3D12_RESOURCE_BARRIER to_present{};
        to_present.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        to_present.Transition.pResource = back_buffers_[frame_index_].Get();
        to_present.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
        to_present.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
        to_present.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd_list_->ResourceBarrier(1, &to_present);
    }

    checkHr(cmd_list_->Close(), "CmdClose");
    ID3D12CommandList* lists[] = {cmd_list_.Get()};
    dx12.commandQueue()->ExecuteCommandLists(1, lists);

    rt_scene.waitForDx12OnCuda(dx12, cuda_stream);

    checkHr(swap_chain_->Present(1, 0), "Present");
    waitForFrame(dx12);

    if (do_capture && readback_buf_) {
        const uint8_t* ptr = nullptr;
        D3D12_RANGE rng{0, static_cast<SIZE_T>(row_pitch) * height_};
        if (SUCCEEDED(readback_buf_->Map(0, &rng, reinterpret_cast<void**>(const_cast<uint8_t**>(&ptr)))) && ptr) {
            auto crc32 = [](const uint8_t* d, size_t len) -> uint32_t {
                uint32_t c = 0xFFFFFFFFu;
                for (size_t i = 0; i < len; ++i) {
                    c ^= d[i];
                    for (int b = 0; b < 8; ++b) c = (c >> 1) ^ ((c & 1u) ? 0xEDB88320u : 0u);
                }
                return ~c;
            };
            auto put32be = [](std::vector<uint8_t>& out, uint32_t v) {
                out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
                out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
                out.push_back(static_cast<uint8_t>(v & 0xFF));
            };
            auto writeChunk = [&](std::vector<uint8_t>& out, const char tag[4], const std::vector<uint8_t>& data) {
                put32be(out, static_cast<uint32_t>(data.size()));
                const size_t s = out.size();
                out.insert(out.end(), tag, tag + 4);
                out.insert(out.end(), data.begin(), data.end());
                put32be(out, crc32(out.data() + s, 4 + data.size()));
            };
            std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
            std::vector<uint8_t> ihdr;
            put32be(ihdr, width_); put32be(ihdr, height_);
            ihdr.push_back(8); ihdr.push_back(6); ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
            writeChunk(png, "IHDR", ihdr);

            const size_t stride_raw = 1 + static_cast<size_t>(width_) * 4;
            std::vector<uint8_t> raw(stride_raw * height_, 0);
            uint32_t s1 = 1, s2 = 0;
            for (uint32_t y = 0; y < height_; ++y) {
                uint8_t* dst = raw.data() + y * stride_raw;
                dst[0] = 0;
                std::memcpy(dst + 1, ptr + static_cast<size_t>(y) * row_pitch, static_cast<size_t>(width_) * 4);
                for (uint32_t x = 0; x < width_; ++x) dst[1 + x * 4 + 3] = 255;
                for (size_t k = 0; k < stride_raw; ++k) {
                    s1 = (s1 + dst[k]) % 65521u;
                    s2 = (s2 + s1) % 65521u;
                }
            }
            std::vector<uint8_t> zdata = {0x78, 0x01};
            size_t pos = 0;
            while (pos < raw.size()) {
                const uint16_t blk = static_cast<uint16_t>(std::min<size_t>(65535u, raw.size() - pos));
                const bool last = (pos + blk >= raw.size());
                zdata.push_back(last ? 1u : 0u);
                zdata.push_back(static_cast<uint8_t>(blk & 0xFF));
                zdata.push_back(static_cast<uint8_t>((blk >> 8) & 0xFF));
                const uint16_t nblk = ~blk;
                zdata.push_back(static_cast<uint8_t>(nblk & 0xFF));
                zdata.push_back(static_cast<uint8_t>((nblk >> 8) & 0xFF));
                zdata.insert(zdata.end(), raw.begin() + pos, raw.begin() + pos + blk);
                pos += blk;
            }
            put32be(zdata, (s2 << 16) | s1);
            writeChunk(png, "IDAT", zdata);
            writeChunk(png, "IEND", {});
            std::ofstream ofs(state_.screenshot_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
            D3D12_RANGE empty_rng{0, 0};
            readback_buf_->Unmap(0, &empty_rng);
        }
        state_.request_screenshot = false;
    }

    frame_index_ = swap_chain_->GetCurrentBackBufferIndex();
}

void DxrViewer::rebindScene(const Dx12Context& dx12, ZeroCopyRtScene& rt_scene) {
    waitForFrame(dx12);
    createDescriptorHeap(dx12, rt_scene);
    state_.camera_moved = true;
}

void DxrViewer::stepFirstPersonCamera(float real_dt) {
    state_.footfall_event = false;
    if (!state_.fp_mode) return;
    if (GetForegroundWindow() != hwnd_) return;

    const float yaw = state_.fp_yaw;
    const float fwd_x = std::sin(yaw);
    const float fwd_z = std::cos(yaw);
    const float right_x = -fwd_z;
    const float right_z = fwd_x;

    float move_x = 0.0f, move_z = 0.0f;
    if (GetAsyncKeyState('W') & 0x8000) { move_x += fwd_x;   move_z += fwd_z; }
    if (GetAsyncKeyState('S') & 0x8000) { move_x -= fwd_x;   move_z -= fwd_z; }
    if (GetAsyncKeyState('D') & 0x8000) { move_x += right_x; move_z += right_z; }
    if (GetAsyncKeyState('A') & 0x8000) { move_x -= right_x; move_z -= right_z; }
    if (GetAsyncKeyState('Q') & 0x8000) { state_.fp_yaw -= 1.8f * real_dt; state_.camera_moved = true; }
    if (GetAsyncKeyState('E') & 0x8000) { state_.fp_yaw += 1.8f * real_dt; state_.camera_moved = true; }

    state_.fp_crouch = ((GetAsyncKeyState('C') & 0x8000) != 0) || ((GetAsyncKeyState(VK_CONTROL) & 0x8000) != 0);
    const float target_eye_y = state_.soil_top_y + (state_.fp_crouch ? 0.24f : 0.72f);
    if (std::fabs(state_.fp_y - target_eye_y) > 1e-4f) {
        state_.fp_y += (target_eye_y - state_.fp_y) * std::min(1.0f, real_dt * 8.0f);
        state_.camera_moved = true;
    }

    const float mlen = std::sqrt(move_x * move_x + move_z * move_z);
    if (mlen > 1e-4f) {
        const float speed = ((GetAsyncKeyState(VK_SHIFT) & 0x8000) ? 0.75f : 0.35f) * (state_.fp_crouch ? 0.5f : 1.0f);
        const float step_dist = speed * real_dt;
        state_.fp_x += (move_x / mlen) * step_dist;
        state_.fp_z += (move_z / mlen) * step_dist;
        state_.fp_stride_accum += step_dist;
        state_.camera_moved = true;

        // Emit alternating left/right physical footfall every 0.24 m of walking stride!
        if (state_.fp_stride_accum >= 0.24f) {
            state_.fp_stride_accum -= 0.24f;
            state_.fp_left_foot = !state_.fp_left_foot;
            const float lat = state_.fp_left_foot ? -0.045f : 0.045f;
            state_.footfall_x = state_.fp_x + right_x * lat;
            state_.footfall_z = state_.fp_z + right_z * lat;
            state_.footfall_event = true;
        }
    }
}

} // namespace grass
