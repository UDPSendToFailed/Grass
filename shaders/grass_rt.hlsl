// DXR 1.1 (HLSL 6.6) Cinematic Hardware Ray-Traced Cellular Grass & Cutaway Terrarium Shader
// Features: 2-bounce RT Indirect GI, 4-sample soft sun shadows, thin-blade chlorophyll SSS,
// multi-octave procedural soil bump & strata, live 3D Richards moisture cross-section, ACES filmic tonemap.

struct RtVertex {
    float4 pos;   // xyz = position, w = tissue_id (grass) / cutaway_flag (soil)
    float4 nrm;   // xyz = normal
    float4 attr;  // x = turgor/moisture, y = chlorophyll/roughness, z = mat_id, w = cell_hash
};

cbuffer FrameConstants : register(b0) {
    float4 cam_pos;      // xyz = camera position, w = fov_tan
    float4 cam_right;    // xyz = right, w = aspect
    float4 cam_up;       // xyz = up, w = frame_index
    float4 cam_forward;  // xyz = forward, w = accum_weight
    float4 sun_dir;      // xyz = normalized toward sun, w = sun_intensity
    uint   width;
    uint   height;
    uint   overlay_mode; // 0 = Photorealistic, 1 = Cellular Turgor Microscope
    uint   frame_seed;
    float4 gfx_params;     // x = exposure, y = sss_strength, z = gi_samples (1..4), w = sky_mode (0=Outdoor, 1=Studio)
    float4 weather_params; // x = rainfall_mm_hr, y = wind_x, z = wind_z, w = time_s
    float4 tool_cursor;    // xyz = 3D tool hit point, w = tool_radius (m)
    float4 fp_params;      // x = fp_mode (0=Terrarium, 1=FP Meadow), y = tool_mode, z = soil_top_y, w = 0
};

RaytracingAccelerationStructure g_tlas : register(t0);

StructuredBuffer<RtVertex> g_soil_vb  : register(t1);
StructuredBuffer<uint>     g_soil_ib  : register(t2);
StructuredBuffer<RtVertex> g_grass_vb : register(t3);
StructuredBuffer<uint>     g_grass_ib : register(t4);
StructuredBuffer<RtVertex> g_root_vb  : register(t5);
StructuredBuffer<uint>     g_root_ib  : register(t6);

// Phase 7+: GPU-generated live procedural textures (Lolium blade micro-anatomy + live soil albedo/normal)
Texture2D<float4> g_blade_tex       : register(t7);
Texture2D<float4> g_soil_albedo_tex : register(t8);
Texture2D<float4> g_soil_normal_tex : register(t9);
SamplerState      g_linear_wrap     : register(s0);

RWTexture2D<float4> g_accum  : register(u0); // RGBA32F linear accumulation
RWTexture2D<float4> g_output : register(u1); // RGBA8_UNORM tonemapped display

uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint seed) {
    seed = pcgHash(seed);
    return float(seed & 0x00FFFFFFu) / 16777216.0;
}

float hash31(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

// Smooth 3D value noise for organic soil granules and depth strata
float valueNoise3D(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);

    float n000 = hash31(i + float3(0, 0, 0));
    float n100 = hash31(i + float3(1, 0, 0));
    float n010 = hash31(i + float3(0, 1, 0));
    float n110 = hash31(i + float3(1, 1, 0));
    float n001 = hash31(i + float3(0, 0, 1));
    float n101 = hash31(i + float3(1, 0, 1));
    float n011 = hash31(i + float3(0, 1, 1));
    float n111 = hash31(i + float3(1, 1, 1));

    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    float nxy0 = lerp(nx00, nx10, f.y);
    float nxy1 = lerp(nx01, nx11, f.y);
    return lerp(nxy0, nxy1, f.z);
}

float fbmSoil(float3 p) {
    float v = 0.0;
    float a = 0.52;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        v += a * valueNoise3D(p);
        p *= 2.13;
        a *= 0.48;
    }
    return v;
}

float3 cosineHemisphere(float3 n, inout uint seed) {
    float r1 = rand01(seed);
    float r2 = rand01(seed);
    float phi = 6.2831853 * r1;
    float cosTheta = sqrt(1.0 - r2);
    float sinTheta = sqrt(r2);

    float3 up = abs(n.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 t = normalize(cross(up, n));
    float3 b = cross(n, t);
    return normalize(t * (cos(phi) * sinTheta) + b * (sin(phi) * sinTheta) + n * cosTheta);
}

float skyHash(float2 p) {
    return frac(sin(dot(p, float2(127.1, 311.7))) * 43758.5453123);
}

float skyNoise(float2 p) {
    float2 i = floor(p);
    float2 f = frac(p);
    // Quintic C2-continuous interpolation eliminates integer grid-line creases on the sky dome
    float2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = skyHash(i);
    float b = skyHash(i + float2(1.0, 0.0));
    float c = skyHash(i + float2(0.0, 1.0));
    float d = skyHash(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

float skyFbm(float2 p) {
    float v = 0.0;
    float amp = 0.5;
    float2 shift = float2(37.2, 17.9);
    const float2x2 rot = float2x2(0.80, -0.60, 0.60, 0.80); // Rotate every octave to break grid alignment
    [unroll]
    for (int i = 0; i < 4; ++i) {
        v += amp * skyNoise(p);
        p = mul(rot, p) * 2.03 + shift;
        amp *= 0.5;
    }
    return v;
}

float henyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
}

// Physically grounded Rayleigh + Mie atmospheric sky (Kasten-Young air mass, HG phase, limb-darkened sun,
// and 3-step Beer-Lambert volumetric-style clouds with silver-lining forward scattering)
float3 evalSky(float3 dir, float3 sunDir) {
    float dayFactor = saturate(sun_dir.w * 1.35);
    float sunElev   = saturate(sunDir.y);
    float rainFrac  = saturate(weather_params.x / 25.0);

    // 1. Optical air mass (Kasten-Young approximation) & wavelength-dependent Rayleigh transmittance
    float mu = max(dir.y, 0.002);
    float elevDeg = asin(saturate(dir.y)) * 57.29578;
    float airMass = 1.0 / (mu + 0.15 * pow(elevDeg + 3.885, -1.253));
    float sunDeg = asin(sunElev) * 57.29578;
    float sunAirMass = 1.0 / (max(sunElev, 0.015) + 0.15 * pow(sunDeg + 3.885, -1.253));

    float3 betaR = float3(0.058, 0.135, 0.331); // Physical Rayleigh wavelength ratio (R < G < B)
    float3 sunTrans = exp(-betaR * min(sunAirMass, 18.0) * 0.42);
    float3 viewExt  = 1.0 - exp(-betaR * min(airMass, 22.0) * 0.55);

    // Rayleigh phase function: (3/16pi) * (1 + cos^2)
    float cosTheta = dot(dir, sunDir);
    float rayPhase = 0.75 * (1.0 + cosTheta * cosTheta);
    float3 rayleighSky = viewExt * lerp(float3(0.55, 0.72, 1.0), sunTrans * 1.35, 0.45) * (0.55 + 0.45 * rayPhase);

    // Warm horizon Mie aerosol band + Henyey-Greenstein forward-scattering aureole (g = 0.76)
    float mieClear = 1.0 - 0.85 * rainFrac;
    float hgHalo = henyeyGreenstein(cosTheta, 0.76);
    float horizonHaze = exp(-max(dir.y, 0.0) * 7.5);
    float3 mieCol = lerp(float3(1.0, 0.52, 0.24), float3(1.0, 0.94, 0.84), saturate(sunElev * 2.2));
    float3 mieSky = mieCol * (hgHalo * 0.55 + horizonHaze * 0.32 * (0.35 + 0.65 * saturate(cosTheta))) * mieClear;

    float3 skyDay = (rayleighSky + mieSky) * (0.45 + 0.65 * saturate(sunElev * 2.5 + 0.15));
    float3 skyNight = lerp(float3(0.030, 0.044, 0.078), float3(0.010, 0.016, 0.038), pow(saturate(dir.y), 0.5));
    float3 sky = lerp(skyNight, skyDay, dayFactor);

    // Limb-darkened 0.53-degree angular solar disk (cos(0.265 deg) ~ 0.999989)
    float sunDisk = smoothstep(0.99978, 0.99996, cosTheta);
    float sunGlow = pow(saturate(cosTheta), 420.0) * 4.5;
    sky += mieCol * sunTrans * (sunDisk * 28.0 + sunGlow) * dayFactor * mieClear;

    // Below-horizon ground bounce
    if (dir.y < 0.0) {
        float3 ground = lerp(float3(0.022, 0.025, 0.030), float3(0.20, 0.22, 0.18), dayFactor);
        sky = lerp(sky * 0.85, ground, saturate(-dir.y * 3.5));
    }

    // 2. Wind-driven domain-warped FBM clouds with 3-step Beer-Lambert optical depth & HG silver lining
    if (dir.y > 0.015) {
        float tCloud = 2.0 / dir.y;
        float2 windDrift = float2(weather_params.y, weather_params.z) * weather_params.w * 0.014
                         + float2(weather_params.w * 0.0035, 0.0);
        float2 cloudUV = dir.xz * tCloud * 0.12 + windDrift;
        // Domain warp for organic billowy cumulus edges
        float2 warp = float2(skyFbm(cloudUV * 1.4 + float2(3.1, 7.4)),
                             skyFbm(cloudUV * 1.4 + float2(8.7, 2.3))) - 0.5;
        float cBase = skyFbm(cloudUV + warp * 0.35);
        float cDetail = skyNoise(cloudUV * 4.2 - windDrift * 1.5);
        float cDensity = cBase * 0.82 + cDetail * 0.18;

        float coverThresh = lerp(0.54, 0.22, rainFrac);
        float cloudAlpha = smoothstep(coverThresh, coverThresh + 0.30, cDensity) * smoothstep(0.015, 0.16, dir.y);

        // 3-step Beer-Lambert shadow march toward sun + powder-sugar multiple scattering
        float tau = 0.0;
        [unroll]
        for (int cs = 1; cs <= 3; ++cs) {
            float2 sUV = cloudUV + warp * 0.35 + sunDir.xz * (0.065 * (float)cs);
            float sDen = max(0.0, skyFbm(sUV) - coverThresh);
            tau += sDen * (1.1 + 1.4 * rainFrac);
        }
        float beer = exp(-tau * 1.8);
        float powder = 1.0 - exp(-tau * 3.2);
        float hgCloud = henyeyGreenstein(cosTheta, 0.72) * 0.65; // Crisp backlit silver lining!
        float directLit = beer * (0.65 + 0.55 * powder) + hgCloud * beer * (1.0 - 0.75 * rainFrac);

        float3 cloudSunCol = lerp(float3(1.0, 0.72, 0.48), float3(1.0, 0.98, 0.95), saturate(sunElev * 2.0));
        float3 cloudAmbCol = lerp(float3(0.32, 0.40, 0.52), float3(0.12, 0.15, 0.20), rainFrac);
        float3 cloudCol = (cloudAmbCol * (0.45 + 0.55 * saturate(cDensity)) + cloudSunCol * directLit * (1.15 - 0.75 * rainFrac))
                        * (0.18 + 0.82 * dayFactor);
        sky = lerp(sky, cloudCol, cloudAlpha * lerp(0.82, 0.97, rainFrac));
    }
    return sky;
}

float3 turgorHeatmap(float t) {
    float3 c0 = float3(0.08, 0.18, 0.88);
    float3 c1 = float3(0.08, 0.82, 0.46);
    float3 c2 = float3(1.00, 0.93, 0.14);
    return (t < 0.5) ? lerp(c0, c1, t * 2.0) : lerp(c1, c2, (t - 0.5) * 2.0);
}

void fetchInterpolatedVertex(uint instId, uint primIdx, float2 bary, out RtVertex outV) {
    uint i0, i1, i2;
    RtVertex v0, v1, v2;
    if (instId == 0) {
        i0 = g_soil_ib[primIdx * 3 + 0];
        i1 = g_soil_ib[primIdx * 3 + 1];
        i2 = g_soil_ib[primIdx * 3 + 2];
        v0 = g_soil_vb[i0]; v1 = g_soil_vb[i1]; v2 = g_soil_vb[i2];
    } else if (instId == 1) {
        i0 = g_grass_ib[primIdx * 3 + 0];
        i1 = g_grass_ib[primIdx * 3 + 1];
        i2 = g_grass_ib[primIdx * 3 + 2];
        v0 = g_grass_vb[i0]; v1 = g_grass_vb[i1]; v2 = g_grass_vb[i2];
    } else {
        i0 = g_root_ib[primIdx * 3 + 0];
        i1 = g_root_ib[primIdx * 3 + 1];
        i2 = g_root_ib[primIdx * 3 + 2];
        v0 = g_root_vb[i0]; v1 = g_root_vb[i1]; v2 = g_root_vb[i2];
    }

    float w0 = 1.0 - bary.x - bary.y;
    float w1 = bary.x;
    float w2 = bary.y;

    outV.pos  = v0.pos  * w0 + v1.pos  * w1 + v2.pos  * w2;
    outV.nrm  = float4(normalize(v0.nrm.xyz * w0 + v1.nrm.xyz * w1 + v2.nrm.xyz * w2),
                       v0.nrm.w * w0 + v1.nrm.w * w1 + v2.nrm.w * w2);
    outV.attr = v0.attr * w0 + v1.attr * w1 + v2.attr * w2;
}

float traceShadow(float3 origin, float3 dir, float tMax) {
    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = 1.5e-4;
    ray.TMax      = tMax;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0x01, ray);
    q.Proceed();
    return (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 0.0 : 1.0;
}

// 2nd-bounce indirect GI ray (captures emerald grass-to-grass bounce & earthy soil bounce!)
float3 traceIndirectBounce(float3 origin, float3 dir, float3 sDir) {
    RayDesc ray;
    ray.Origin    = origin;
    ray.Direction = dir;
    ray.TMin      = 2e-4;
    ray.TMax      = 0.35;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xFF, ray); // Primary camera ray hits all geometry including 3D raindrops (0x02)
    q.Proceed();

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        return evalSky(dir, sDir) * 0.85;
    }

    uint instId = q.CommittedInstanceID();
    RtVertex bv = (RtVertex)0;
    fetchInterpolatedVertex(instId, q.CommittedPrimitiveIndex(), q.CommittedTriangleBarycentrics(), bv);
    float3 bN = bv.nrm.xyz;
    if (dot(bN, dir) > 0.0) bN = -bN;
    float bNdotL = saturate(dot(bN, sDir)) * 0.7 + 0.3;

    if (instId == 1) {
        return float3(0.14, 0.42, 0.06) * bNdotL * sun_dir.w * 1.4;
    } else if (instId == 0) {
        return float3(0.24, 0.16, 0.09) * bNdotL * sun_dir.w * 0.9;
    } else {
        return float3(0.62, 0.54, 0.40) * bNdotL * sun_dir.w * 0.9;
    }
}

float3 acesToneMap(float3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= width || dtid.y >= height) return;

    uint seed = pcgHash(dtid.x + dtid.y * 65537u + frame_seed * 19349663u);

    // Only apply sub-pixel AA jitter when temporally accumulating; otherwise trace pixel center to prevent thin-blade shimmer!
    float jx = (cam_forward.w < 0.99) ? (rand01(seed) - 0.5) : 0.0;
    float jy = (cam_forward.w < 0.99) ? (rand01(seed) - 0.5) : 0.0;
    float2 uv = (float2(dtid.xy) + float2(0.5 + jx, 0.5 + jy)) / float2(width, height);
    float2 ndc = float2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    float fovTan = cam_pos.w;
    float aspect = cam_right.w;
    float3 rayDir = normalize(
        cam_forward.xyz +
        cam_right.xyz * (ndc.x * aspect * fovTan) +
        cam_up.xyz    * (ndc.y * fovTan));

    RayDesc ray;
    ray.Origin    = cam_pos.xyz;
    ray.Direction = rayDir;
    ray.TMin      = 1e-4;
    ray.TMax      = 50.0;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xFF, ray); // Primary camera ray hits all geometry including 3D raindrops (0x02)
    q.Proceed();

    float3 sDir = normalize(sun_dir.xyz);
    float3 radiance = float3(0, 0, 0);

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        uint instId = q.CommittedInstanceID();
        uint primIdx = q.CommittedPrimitiveIndex();
        float2 bary = q.CommittedTriangleBarycentrics();

        RtVertex hitV = (RtVertex)0;
        fetchInterpolatedVertex(instId, primIdx, bary, hitV);

        float3 hitPos = ray.Origin + ray.Direction * q.CommittedRayT();
        float3 N = hitV.nrm.xyz;
        if (dot(N, rayDir) > 0.0) N = -N;

        // 4-sample stratified soft sun shadow inside solar disk cone (low-discrepancy Vogel disk -> zero static shimmer!)
        float3 sunUp = abs(sDir.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
        float3 sunT  = normalize(cross(sunUp, sDir));
        float3 sunB  = cross(sDir, sunT);
        float baseAng = frac(dot(float2(dtid.xy), float2(0.06711056, 0.00583715)) * 52.9829189) * 6.2831853;
        float shadow = 0.0;
        [unroll]
        for (int s = 0; s < 4; ++s) {
            float sr1 = baseAng + (float)s * 2.3999632;
            float sr2 = sqrt(((float)s + 0.5) * 0.25) * 0.032;
            float3 softSunDir = normalize(sDir + (sunT * cos(sr1) + sunB * sin(sr1)) * sr2);
            shadow += traceShadow(hitPos + N * 3e-4, softSunDir, 6.0);
        }
        shadow *= 0.25;

        // Low-variance stratified 2nd-bounce Indirect GI + AO (golden-angle Fibonacci hemisphere + analytical sky floor)
        int giCount = clamp((int)(gfx_params.z + 0.5), 2, 4);
        float3 giT = normalize(cross(abs(N.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0), N));
        float3 giB = cross(N, giT);
        float3 rtGI = float3(0, 0, 0);
        for (int g = 0; g < giCount; ++g) {
            float u1 = ((float)g + 0.5) / (float)giCount;
            float phi = baseAng + (float)g * 2.3999632;
            float r = sqrt(u1);
            float3 bDir = normalize(giT * (r * cos(phi)) + giB * (r * sin(phi)) + N * sqrt(max(0.0, 1.0 - u1)));
            rtGI += min(traceIndirectBounce(hitPos + N * 4e-4, bDir, sDir), float3(1.6, 1.6, 1.6));
        }
        rtGI /= float(giCount);
        float3 skyBase = evalSky(normalize(N * 0.6 + float3(0, 0.8, 0)), sDir) * 0.42;
        float3 indirectGI = lerp(skyBase, rtGI, 0.68);

        float3 sunLight = float3(1.06, 0.96, 0.83) * sun_dir.w * 1.95;

        if (instId == 3) {
            // 3D Refractive Water: raindrop streaks (attr.w < 0.5) & 3D physical spherical dew beads (attr.w >= 0.5)
            bool isDewBead = (hitV.attr.w > 0.5);
            float2 bary = q.CommittedTriangleBarycentrics();
            float3 V = -rayDir;
            float3 dropN = isDewBead
                ? normalize(N)
                : normalize(float3(bary.x - 0.5, 0.20, bary.y - 0.5) + V * 0.40);
            float vdotn = saturate(dot(dropN, V));
            float fresnel = 0.020 + 0.980 * pow(1.0 - vdotn, 5.0);

            float3 refrD = refract(rayDir, dropN, 1.0 / 1.333);
            if (dot(refrD, refrD) < 1e-6) refrD = rayDir; // Guard against grazing-angle zero vector / NaN
            RayDesc bgRay;
            bgRay.Origin    = hitPos + rayDir * 0.0002;
            bgRay.Direction = isDewBead
                ? normalize(refrD) // True Snell glass lens refraction for 3D dew beads
                : normalize(rayDir + dropN * 0.012);
            bgRay.TMin      = 0.0;
            bgRay.TMax      = 50.0;
            RayQuery<RAY_FLAG_NONE> bgQ;
            bgQ.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0x05, bgRay); // 0x05 = soil+grass+roots (excludes rain 0x02!)
            bgQ.Proceed();

            float3 bgCol = evalSky(bgRay.Direction, sDir);
            if (bgQ.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                uint bgInst = bgQ.CommittedInstanceID();
                RtVertex bv = (RtVertex)0;
                fetchInterpolatedVertex(bgInst, bgQ.CommittedPrimitiveIndex(), bgQ.CommittedTriangleBarycentrics(), bv);
                float3 bN = bv.nrm.xyz;
                if (dot(bN, bgRay.Direction) > 0.0) bN = -bN;
                float bNdotL = saturate(dot(bN, sDir)) * 0.65 + 0.35;
                if (bgInst == 1)      bgCol = float3(0.06, 0.22, 0.03) * bNdotL * sun_dir.w * 1.4 + indirectGI * 0.35;
                else if (bgInst == 0) bgCol = float3(0.11, 0.075, 0.045) * bNdotL * sun_dir.w * 1.1 + indirectGI * 0.25;
                else                  bgCol = float3(0.50, 0.44, 0.34) * bNdotL * sun_dir.w;
            } else if (bgRay.Direction.y < -1e-4) {
                // Ground backdrop behind rain
                float tG = -bgRay.Origin.y / bgRay.Direction.y;
                if (tG > 0.0 && tG < 30.0) {
                    bgCol = lerp(float3(0.22, 0.23, 0.19), evalSky(float3(bgRay.Direction.x, 0.02, bgRay.Direction.z), sDir), saturate(tG / 8.0));
                }
            }

            float3 skyRefl = evalSky(reflect(rayDir, dropN), sDir);
            float3 H = normalize(sDir + V);
            float sunGlint = pow(saturate(dot(dropN, H)), 240.0) * 1.8 * (1.0 - 0.55 * saturate(weather_params.x / 25.0));
            // Taper alpha softly along the motion-blurred streak (brighter head, faint tail)
            float edgeSoft = 1.0 - abs(bary.x * 2.0 - 1.0);
            float dropAlpha = saturate((0.28 + 0.34 * fresnel) * (0.50 + 0.50 * edgeSoft));
            float3 streakCol = lerp(float3(0.76, 0.82, 0.88), skyRefl, 0.65) + sunLight * sunGlint;
            radiance = lerp(bgCol, streakCol, dropAlpha);
        } else if (instId == 0) {
            if (hitV.pos.w > 1.5) {
                // Physically-based shallow puddle water: animated wind capillary waves, multi-cell raindrop rings,
                // real 1-bounce DXR mirror reflections of surrounding grass/soil/sky, Snell bed refraction, & spectral Beer-Lambert absorption
                float depthM = max(hitV.attr.z, 0.0002);
                float3 V = -rayDir;
                float tAnim = weather_params.w;
                float windMag = length(weather_params.yz);
                float2 wDir = (windMag > 1e-3) ? (weather_params.yz / windMag) : float2(0.8, 0.6);
                float waveAmp = 0.003 + 0.009 * saturate(windMag * 0.35);
                float ph1 = dot(hitPos.xz, wDir * 240.0 + float2(-wDir.y, wDir.x) * 90.0) - tAnim * 6.5;
                float ph2 = dot(hitPos.xz, wDir * 390.0 - float2(-wDir.y, wDir.x) * 170.0) - tAnim * 9.8;
                float rip1 = (cos(ph1) * 0.65 + sin(ph2) * 0.35) * waveAmp;
                float rip2 = (sin(ph1 * 0.93 + 1.1) * 0.65 - cos(ph2 * 1.07) * 0.35) * waveAmp;

                // Overlapping 2-layer concentric raindrop impact ripples on puddles when raining
                float rainAmt = saturate(weather_params.x / 20.0);
                if (rainAmt > 0.02) {
                    [unroll]
                    for (int rl = 0; rl < 2; ++rl) {
                        float scale = (rl == 0) ? 34.0 : 52.0;
                        float2 uvR = hitPos.xz * scale + float2(rl * 13.7, rl * 7.3);
                        float2 rc = floor(uvR);
                        float2 rf = frac(uvR) - 0.5;
                        float rHash = frac(sin(dot(rc, float2(127.1, 311.7))) * 43758.5453);
                        float phase = frac(tAnim * (1.8 + 0.7 * rl) + rHash);
                        float distR = length(rf);
                        float rad = phase * 0.48;
                        float ring = sin((distR - rad) * 48.0) * exp(-abs(distR - rad) * 20.0) * (1.0 - phase) * smoothstep(0.50, 0.34, distR);
                        float2 rdir = rf / max(distR, 1e-4);
                        rip1 += rdir.x * ring * 0.055 * rainAmt;
                        rip2 += rdir.y * ring * 0.055 * rainAmt;
                    }
                }
                float3 waterN = normalize(float3(rip1, 1.0, rip2));
                float vdotn = saturate(dot(waterN, V));
                float F0 = 0.020; // Dielectric water n = 1.333
                float fresnel = F0 + (1.0 - F0) * pow(1.0 - vdotn, 5.0);
                float3 reflDir = reflect(rayDir, waterN);

                // Real 1-bounce DXR ray-traced reflection of surrounding grass blades, soil rims, and physical sky!
                float3 reflCol = evalSky(reflDir, sDir);
                RayDesc reflRay;
                reflRay.Origin    = hitPos + float3(0, 0.0006, 0);
                reflRay.Direction = reflDir;
                reflRay.TMin      = 0.0008;
                reflRay.TMax      = 2.0;
                RayQuery<RAY_FLAG_NONE> rqRefl;
                rqRefl.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0x03, reflRay); // Soil + Grass (skip raindrops)
                rqRefl.Proceed();
                if (rqRefl.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                    uint rInst = rqRefl.CommittedInstanceID();
                    RtVertex rv = (RtVertex)0;
                    fetchInterpolatedVertex(rInst, rqRefl.CommittedPrimitiveIndex(), rqRefl.CommittedTriangleBarycentrics(), rv);
                    float3 rN = normalize(rv.nrm.xyz);
                    if (dot(rN, reflDir) > 0.0) rN = -rN;
                    float rNdotL = saturate(dot(rN, sDir));
                    float3 rAlb = (rInst == 1)
                        ? lerp(float3(0.32, 0.25, 0.09), float3(0.04, 0.20, 0.025), saturate(rv.attr.x) * saturate(rv.attr.y))
                        : float3(0.08, 0.055, 0.038);
                    reflCol = rAlb * (indirectGI * 0.75 + sunLight * rNdotL * 0.85);
                }

                // Sharp GGX-like solar specular glint on capillary ripples
                float3 H = normalize(sDir + V);
                float sunGlint = pow(saturate(dot(waterN, H)), 480.0) * 3.8 * shadow * (1.0 - 0.75 * rainAmt);

                // Snell's law refracted soil bed + wavelength-dependent Beer-Lambert water absorption (R > G > B)
                float3 refrDir = refract(rayDir, waterN, 1.0 / 1.333);
                float2 bedUV = (hitPos.xz + refrDir.xz * (depthM / max(-refrDir.y, 0.25))) * 7.5;
                float4 bedTex = g_soil_albedo_tex.SampleLevel(g_linear_wrap, bedUV, 0);
                float3 wetBed = float3(0.068, 0.048, 0.030) * (bedTex.rgb * 1.85) * (indirectGI * 0.75 + sunLight * saturate(dot(waterN, sDir)) * shadow);
                float3 transmittance = exp(-depthM * float3(26.0, 14.0, 10.0));
                float3 scatterCol = float3(0.018, 0.036, 0.040) * (indirectGI * 0.65 + sunLight * 0.25 * shadow);
                float3 bodyCol = wetBed * transmittance + scatterCol * (1.0 - transmittance);

                radiance = lerp(bodyCol, reflCol, saturate(fresnel * 1.05)) + sunLight * sunGlint;
            } else {
            // Phase 7+: Live GPU Procedural Soil Texture + Twomey / Angstrom wet soil optics + RothC humus
            float moist = saturate(hitV.attr.x);
            float humus = saturate(hitV.attr.y * 0.45);
            float soilType = hitV.attr.w; // 0 = Loam, 1 = Sand, 2 = Clay
            float depthFrac = saturate(hitPos.y / 0.118);

            // Triplanar UV selection (XZ for topsoil/bottom, XY for front/back cutaway, ZY for side walls)
            // Dual-scale rotated macro sampling eliminates any visible tiling on the 2048x2048 soil texture
            float2 soilUV = (abs(N.y) > 0.5) ? (hitPos.xz * 7.5)
                          : ((abs(N.z) > 0.5) ? (hitPos.xy * 7.5) : (hitPos.zy * 7.5));
            float2 soilMacroUV = float2(soilUV.x * 0.22 - soilUV.y * 0.17, soilUV.x * 0.17 + soilUV.y * 0.22) + float2(0.31, 0.67);
            float4 texAlb = g_soil_albedo_tex.SampleLevel(g_linear_wrap, soilUV, 0);
            float4 texMac = g_soil_albedo_tex.SampleLevel(g_linear_wrap, soilMacroUV, 0);
            float4 texNrm = g_soil_normal_tex.SampleLevel(g_linear_wrap, soilUV, 0);
            texAlb.rgb = lerp(texAlb.rgb, texAlb.rgb * (0.72 + 0.56 * texMac.rgb), 0.55);

            // Transform tangent-space live soil micro-normal into world space
            float3 tN = texNrm.xyz * 2.0 - 1.0;
            float3 upRef = (abs(N.y) < 0.95) ? float3(0, 1, 0) : float3(0, 0, 1);
            float3 T = normalize(cross(upRef, N));
            float3 B = cross(N, T);
            float3 soilN = normalize(T * tN.x + B * tN.y + N * tN.z);
            float microAO = texNrm.w;

            // Soil texture base colors (USDA Loam, Sand, Clay)
            float3 dryTint = float3(1.28, 0.92, 0.58);
            float dryAlbedoScalar = 0.141; // Organic loam dry diffuse albedo
            float wetAlbedoScalar = 0.082; // Organic loam wet diffuse albedo (Twomey internal reflection)
            if (soilType > 0.5 && soilType < 1.5) {
                dryTint = float3(1.36, 1.08, 0.72); // Quartz sand
                dryAlbedoScalar = 0.182;
                wetAlbedoScalar = 0.091;
            } else if (soilType >= 1.5) {
                dryTint = float3(1.22, 0.78, 0.52); // Reddish-brown clay
                dryAlbedoScalar = 0.125;
                wetAlbedoScalar = 0.068;
            }

            // Depth horizon stratification + RothC humus enrichment darkening in topsoil
            float horizonScale = lerp(1.15, 0.74, smoothstep(0.55, 1.0, depthFrac));
            float humusDarken  = lerp(1.0, 0.56, humus * smoothstep(0.5, 1.0, depthFrac));
            float3 procDetail  = texAlb.rgb * 2.0; // Centered around 1.0

            // Twomey/Angstrom water film internal reflection darkening
            float twomeyScale = lerp(dryAlbedoScalar, wetAlbedoScalar, smoothstep(0.05, 0.85, moist));
            float3 albedo = dryTint * twomeyScale * horizonScale * humusDarken * procDetail;

            float ndotl = saturate(dot(soilN, sDir));
            float3 V = -rayDir;
            float3 H = normalize(sDir + V);
            float vdotn = saturate(dot(soilN, V));

            // Dielectric water film Fresnel F0 = ((1.333 - 1)/(1.333 + 1))^2 = 0.020 (eliminates white frost glare!)
            float F0 = 0.020;
            float fresnelWater = F0 + (1.0 - F0) * pow(1.0 - vdotn, 5.0);
            float rough = texAlb.a;
            float specExp = lerp(64.0, 12.0, rough);
            float spec = pow(saturate(dot(soilN, H)), specExp) * fresnelWater * lerp(0.15, 0.95, moist) * ndotl;

            float groundBaseAO = lerp(0.74, 1.0, smoothstep(0.0, 0.018, hitPos.y));
            radiance = albedo * (indirectGI * 0.72 * microAO * groundBaseAO + sunLight * ndotl * shadow) + sunLight * spec * shadow;

            if (hitV.pos.w > 0.5) {
                // Cutaway glass cross-section: trace 2.5 cm into the soil behind the glass (mask 0x04 = roots only)
                // to reveal the exact 3D root network embedded in the soil with Beer-Lambert depth attenuation.
                RayDesc rRay;
                rRay.Origin    = hitPos + rayDir * 0.0001;
                rRay.Direction = rayDir;
                rRay.TMin      = 0.0;
                rRay.TMax      = 0.025;
                RayQuery<RAY_FLAG_NONE> rq;
                rq.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0x04, rRay);
                rq.Proceed();
                if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                    RtVertex rootV = (RtVertex)0;
                    fetchInterpolatedVertex(2, rq.CommittedPrimitiveIndex(), rq.CommittedTriangleBarycentrics(), rootV);
                    float3 rN = rootV.nrm.xyz;
                    if (dot(rN, rayDir) > 0.0) rN = -rN;
                    // Procedural cortex striations + suberization (warmer tan near crown, creamy-white young tips) + root-hair rim
                    float stria = 0.90 + 0.20 * sin(rootV.pos.y * 950.0 + rootV.attr.w * 25.0);
                    float suber = saturate((rootV.pos.y - 0.04) / 0.08);
                    float3 youngTip = float3(0.90, 0.85, 0.70);
                    float3 suberized = float3(0.66, 0.54, 0.37);
                    float3 rootAlbedo = lerp(youngTip, suberized, suber * 0.55) * stria * (0.88 + 0.24 * rootV.attr.w);
                    float rndotl = saturate(dot(rN, sDir));
                    float rRim = pow(1.0 - saturate(dot(rN, V)), 2.8) * 0.22;
                    float3 rootCol = rootAlbedo * (indirectGI * 0.85 + sunLight * (0.35 + 0.65 * rndotl) * (0.35 + 0.65 * shadow))
                                   + float3(0.88, 0.84, 0.72) * rRim * (indirectGI + sunLight * 0.35);
                    float vis = exp(-rq.CommittedRayT() * 68.0);
                    radiance = lerp(radiance, rootCol, saturate(vis * 0.92));
                }

                float fres = pow(1.0 - saturate(dot(N, V)), 4.0);
                float3 refl = evalSky(reflect(rayDir, N), sDir);
                radiance = lerp(radiance, refl, fres * 0.16);
            }
            }
        } else if (instId == 1) {
            float turgor = saturate(hitV.attr.x);
            float chl    = saturate(hitV.attr.y);
            float hash   = hitV.attr.w;
            bool isLitter = (hitV.pos.w >= 99.5);
            float decayProg = isLitter ? saturate(hitV.pos.w - 100.0) : 0.0;
            // Strip packed spikelet/P/K flags from hitV.nrm.w with +1e-3 rounding guard for true embolism
            float kDefQ_all  = floor((hitV.nrm.w + 1e-3) / 32.0);
            float remP1_all  = max(0.0, hitV.nrm.w - kDefQ_all * 32.0);
            float pDefQ_all  = floor((remP1_all + 1e-3) / 8.0);
            float remP2_all  = max(0.0, remP1_all - pDefQ_all * 8.0);
            float spikeF_all = floor((remP2_all + 1e-3) * 0.5);
            float emb        = saturate(remP2_all - spikeF_all * 2.0);
            float hFrac  = saturate((hitPos.y - fp_params.z) / 0.055);
            float ndotl  = saturate(dot(N, sDir));

            if (overlay_mode == 1) {
                // Turgor pressure microscope heatmap
                float3 heat = turgorHeatmap(turgor);
                float cellEdge = (min(min(bary.x, bary.y), 1.0 - bary.x - bary.y) < 0.045) ? 0.38 : 1.0;
                radiance = heat * cellEdge * (0.45 + 0.55 * ndotl);
            } else if (overlay_mode == 2) {
                // Nitrogen & Chlorophyll overlay (purple-red = N starved, vibrant green = N rich)
                float3 colN = lerp(float3(0.65, 0.18, 0.45), float3(0.10, 0.85, 0.25), chl);
                radiance = colN * (0.45 + 0.55 * ndotl);
            } else if (overlay_mode == 3) {
                // Xylem Cavitation Embolism & Litter Decay overlay
                float3 colE = isLitter
                    ? lerp(float3(0.95, 0.72, 0.12), float3(0.35, 0.18, 0.05), decayProg)
                    : lerp(float3(0.10, 0.70, 0.85), float3(0.95, 0.12, 0.10), emb);
                radiance = colE * (0.45 + 0.55 * ndotl);
            } else if (isLitter) {
                // Decomposing grass clipping: sample blade vascular veins + microbial spotting as RothC decay progresses
                float4 litTex = g_blade_tex.SampleLevel(g_linear_wrap, float2(saturate(hitV.attr.z), frac(hitPos.x * 18.0 + hitPos.z * 18.0 + hash)), 0);
                float veinMod = 0.82 + 0.36 * litTex.r;
                float mottle = 0.5 + 0.5 * sin(hitPos.x * 420.0 + hash * 19.0) * cos(hitPos.z * 420.0 - hash * 13.0);
                float spotMask = smoothstep(0.68, 0.92, mottle) * smoothstep(0.15, 0.85, decayProg);
                float3 freshGreen = float3(0.10, 0.30, 0.05);
                float3 goldenHay  = float3(0.52, 0.41, 0.15);
                float3 darkMulch  = float3(0.14, 0.085, 0.038);
                // Start from the blade's actual chlorophyll when it fell (dead straw stays straw; fresh green clippings desiccate to hay)
                float3 startCol   = lerp(goldenHay, freshGreen, saturate(chl * 1.15));
                float3 litCol = (decayProg < 0.4)
                    ? lerp(startCol, goldenHay, decayProg / 0.4)
                    : lerp(goldenHay, darkMulch, (decayProg - 0.4) / 0.6);
                litCol = lerp(litCol * veinMod, darkMulch * 0.75, spotMask * 0.55);
                radiance = litCol * (0.86 + 0.28 * hash) * (indirectGI * 0.70 + sunLight * ndotl * shadow);
            } else {
                // Unpack collision-free per-blade dew/frost [0..4] + longitudinal UV v with +1e-3 barycentric guard
                float bladeU = saturate(hitV.attr.z);
                float packedW = max(hitV.pos.w - 10.0, 0.0);
                float frostQ  = floor((packedW + 1e-3) / 12.0);
                float remW    = max(0.0, packedW - frostQ * 12.0);
                float dewQ    = floor((remW + 1e-3) / 2.0);
                float bladeV  = saturate(remW - dewQ * 2.0);
                float dewAmt   = saturate(dewQ / 4.0);
                float frostAmt = saturate(frostQ / 4.0);

                float4 bladeTex = g_blade_tex.SampleLevel(g_linear_wrap, float2(bladeU, bladeV), 0);
                float veinAlbedo = bladeTex.r * 2.0; // ~0.82..1.18
                float waxGloss   = bladeTex.g;       // 0..1 (highest on midrib keel & ribs)
                float ribSlopeX  = (bladeTex.b - 0.5) * 2.0;
                float sssMask    = bladeTex.a;

                // Lolium perenne signature anatomy: adaxial (upper) face is matte & ribbed; abaxial (lower) face is smooth & glossy!
                float isAbaxial = q.CommittedTriangleFrontFace() ? 0.0 : 1.0;

                // Perturb blade normal across parallel vascular ribs (strong on upper face, smooth on glossy underside) + micro-droplet/frost shimmer
                float3 bSide = normalize(cross(float3(0, 1, 0), N + float3(1e-4, 0, 1e-4)));
                float dropSparkle = sin(bladeU * 90.0 + hash * 17.0) * cos(bladeV * 320.0 - hash * 23.0);
                float ribStrength = lerp(0.38, 0.08, isAbaxial);
                float3 leafN = normalize(N + bSide * (ribSlopeX * ribStrength + dropSparkle * (dewAmt * 0.14 + frostAmt * 0.25)));
                float leafNdotL = saturate(dot(leafN, sDir));

                // Physically balanced Lolium perenne chlorophyll reflectance (10..18% PAR green, rich emerald -> meadow lime, zero white washout!)
                float3 baseGreen = lerp(float3(0.015, 0.115, 0.018), float3(0.042, 0.165, 0.012), hash);
                float3 tipGreen  = lerp(float3(0.055, 0.265, 0.030), float3(0.135, 0.345, 0.022), hash);
                float3 healthy   = lerp(baseGreen, tipGreen, pow(hFrac, 0.80)) * veinAlbedo;
                // Paler sheath + crisp ligule/collar band at bladeV ~ 0.22 + diagnostic pinkish-red basal sheath anthocyanin blush
                float sheathMask = 1.0 - smoothstep(0.18, 0.24, bladeV);
                float collarBand = exp(-pow((bladeV - 0.22) * 45.0, 2.0));
                float crownBlush = (1.0 - smoothstep(0.02, 0.13, bladeV)) * (0.22 + 0.45 * hash);
                healthy = lerp(healthy, float3(0.10, 0.21, 0.055) * veinAlbedo, sheathMask * 0.40);
                healthy = lerp(healthy, float3(0.24, 0.075, 0.095) * veinAlbedo, crownBlush * 0.45);
                healthy = lerp(healthy, float3(0.24, 0.32, 0.10), collarBand * 0.42);
                float3 drought   = float3(0.46, 0.36, 0.12) * veinAlbedo;
                float3 albedo    = lerp(drought, healthy, saturate(turgor * 1.15) * chl);

                // Unpack spikelet flag + P/K deficiency (already decoded above with +1e-3 barycentric guard)
                float spikeFlag = spikeF_all;
                float pDefAmt = saturate(pDefQ_all / 3.0);
                float kDefAmt = saturate(kDefQ_all / 3.0);

                // Phosphorus deficiency: anthocyanin purpling on older leaves & basal sheaths
                if (pDefAmt > 0.05) {
                    float purpMask = saturate(0.45 + 0.55 * (1.0 - smoothstep(0.15, 0.65, bladeV)));
                    albedo = lerp(albedo, float3(0.16, 0.075, 0.135) * veinAlbedo, pDefAmt * purpMask * 0.72);
                }
                // Potassium deficiency: older-leaf outer margin & tip chlorosis/necrotic scorch
                if (kDefAmt > 0.05) {
                    float edgeScorch = smoothstep(0.58, 0.96, abs(bladeU * 2.0 - 1.0)) * 0.85 + smoothstep(0.68, 0.98, bladeV) * 0.95;
                    albedo = lerp(albedo, float3(0.42, 0.28, 0.08) * veinAlbedo, saturate(edgeScorch) * kDefAmt * 0.85);
                }

                // Phase 19: 3D Lolium perenne spikelet bracts — plump overlapping florets with crease AO, subtle glume edges, and normal relief
                if (spikeFlag >= 1.0 && bladeV > 0.62) {
                    float spU = (bladeV - 0.62) / 0.38;
                    float distCenter = abs(bladeU - 0.5) * 2.0;
                    float rachisMask = 1.0 - smoothstep(0.08, 0.20, distCenter);
                    float floretPhase = spU * 26.0 - distCenter * 1.4;
                    float floretWave = frac(floretPhase);
                    // Deep crease AO at base of each overlapping floret bract + subtle papery rim (no bright white stripes)
                    float creaseAO = lerp(0.42, 1.0, smoothstep(0.0, 0.28, floretWave));
                    float paperyMargin = smoothstep(0.84, 0.97, floretWave) * 0.45 + smoothstep(0.82, 0.98, distCenter) * 0.30;
                    float3 anthocyanin = float3(0.20, 0.12, 0.16); // Subtle purplish-olive Lolium floret blush
                    float3 paleGlume   = float3(0.46, 0.49, 0.40); // Natural muted papery sage-cream margin
                    float3 ripeStraw   = float3(0.44, 0.35, 0.18);
                    float3 floretCol   = lerp(lerp(healthy * 0.78, anthocyanin, 0.45), ripeStraw, saturate((spikeFlag - 1.0) * 0.75));
                    floretCol = lerp(floretCol, paleGlume, saturate(paperyMargin)) * creaseAO;
                    albedo = lerp(floretCol, float3(0.14, 0.28, 0.06), rachisMask * 0.85);
                    // 3D normal bump across overlapping bract ridges
                    float3 bUpSp = normalize(cross(bSide, leafN));
                    leafN = normalize(leafN + bUpSp * ((floretWave - 0.5) * 0.45) + bSide * ((bladeU - 0.5) * 0.35));
                    leafNdotL = saturate(dot(leafN, sDir));
                }

                // Phase 20: Crystalline white frost/rime concentrated on radiatively cooled leaf margins & tips
                if (frostAmt > 0.01) {
                    float edgeMask = smoothstep(0.35, 0.95, abs(bladeU * 2.0 - 1.0)) * 0.6 + smoothstep(0.30, 0.95, bladeV) * 0.65;
                    float rimeCov = saturate(frostAmt * (0.45 + 0.85 * edgeMask));
                    albedo = lerp(albedo, float3(0.84, 0.90, 0.96), rimeCov * 0.82);
                }

                // 3D physical dew beads are now ray-traced as real 3D refractive geometry (instId == 3);
                // keep only the subtle wet-cuticle sheen on the leaf surface itself.
                float backlit = pow(saturate(dot(-sDir, rayDir)), 3.2) * 0.65 + saturate(dot(-leafN, sDir)) * 0.45;
                float3 sssColor = float3(0.22, 0.56, 0.05) * chl * saturate(turgor + 0.25) * (0.35 + 0.65 * hFrac) * sssMask * gfx_params.y;

                // Crisp, narrow waxy cuticle specular along parallel ribs + wet dew/rain sheen
                float3 H = normalize(sDir - rayDir);
                float rainWet = max(saturate(weather_params.x / 12.0), dewAmt);
                float waxPower = lerp(52.0, 165.0, waxGloss) + isAbaxial * 115.0 + rainWet * 110.0 + frostAmt * 140.0;
                float waxScale = lerp(0.035, 0.145, waxGloss) + isAbaxial * 0.16 + rainWet * 0.20 + frostAmt * 0.28;
                float fres = 0.020 + 0.980 * pow(1.0 - saturate(dot(leafN, -rayDir)), 5.0);
                float spec = pow(saturate(dot(leafN, H)), waxPower) * waxScale * (0.45 + 0.55 * fres);
                float3 beadSky = float3(0.0, 0.0, 0.0);

                float crownContactAO = lerp(0.66, 1.0, smoothstep(0.0, 0.09, bladeV));
                float overcastAtten = 1.0 - 0.65 * saturate(weather_params.x / 25.0);
                float3 wetAmb = indirectGI * (0.82 + 0.25 * rainWet) * crownContactAO;
                radiance = albedo * (wetAmb + sunLight * overcastAtten * leafNdotL * shadow)
                         + sssColor * sunLight * overcastAtten * backlit * (0.35 + 0.65 * shadow)
                         + sunLight * spec * (0.35 + 0.65 * shadow)
                         + beadSky;
            }
        } else {
            // Living underground fibrous roots: cortex striations, suberization gradient, & root-hair rim sheen
            float stria = 0.90 + 0.20 * sin(hitPos.y * 950.0 + hitV.attr.w * 25.0);
            float suber = saturate((hitPos.y - 0.04) / 0.08);
            float3 youngTip = float3(0.88, 0.83, 0.68);
            float3 suberized = float3(0.64, 0.52, 0.35);
            float3 rootAlbedo = lerp(youngTip, suberized, suber * 0.55) * stria * (0.88 + 0.24 * hitV.attr.w);
            float ndotl = saturate(dot(N, sDir));
            float rRim = pow(1.0 - saturate(dot(N, -rayDir)), 2.8) * 0.20;
            radiance = rootAlbedo * (indirectGI * 0.80 + sunLight * (0.30 + 0.70 * ndotl) * shadow)
                     + float3(0.88, 0.84, 0.72) * rRim * (indirectGI + sunLight * 0.35);
        }
    } else {
        // Phase 13: In First-Person Meadow mode, extend textured meadow soil ground plane under the 7x7 instanced grass!
        if (rayDir.y < -0.001) {
            float planeY = (fp_params.x > 0.5) ? fp_params.z : 0.0;
            float tFloor = (planeY - ray.Origin.y) / rayDir.y;
            if (tFloor > 0.0 && tFloor < 48.0) {
                float3 fp = ray.Origin + rayDir * tFloor;
                float3 sunUp = abs(sDir.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
                float3 sunT  = normalize(cross(sunUp, sDir));
                float3 sunB  = cross(sDir, sunT);
                float sh = 0.0;
                [unroll]
                for (int s = 0; s < 4; ++s) {
                    float sr1 = (rand01(seed) + float(s)) * (6.2831853 * 0.25);
                    float sr2 = sqrt(rand01(seed)) * 0.035;
                    float3 softSun = normalize(sDir + (sunT * cos(sr1) + sunB * sin(sr1)) * sr2);
                    sh += traceShadow(fp + float3(0, 2e-4, 0), softSun, 5.0);
                }
                sh *= 0.25;
                if (fp_params.x > 0.5) {
                    // Natural garden loam & mossy turf surround outside the real physical lawn bed
                    float4 mTex = g_soil_albedo_tex.SampleLevel(g_linear_wrap, fp.xz * 4.5, 0);
                    float3 mGround = float3(0.085, 0.095, 0.055) * (mTex.rgb * 1.7);
                    float fog = exp(-tFloor * 0.14);
                    float3 meadowCol = mGround * (0.42 + 0.58 * sh);
                    radiance = lerp(evalSky(rayDir, sDir), meadowCol, fog);
                } else if (gfx_params.w < 0.5) {
                    // Natural outdoor ground: rotated multi-scale loam/mossy earth with bump normal & zero visible tiling
                    float2 uvA = fp.xz * 3.8;
                    float2 uvB = float2(fp.x * 1.05 - fp.z * 0.62, fp.x * 0.62 + fp.z * 1.05) + float2(0.41, 0.29);
                    float2 uvM = float2(fp.x * 0.21 + fp.z * 0.14, -fp.x * 0.14 + fp.z * 0.21) + float2(0.73, 0.19);
                    float4 texFine  = g_soil_albedo_tex.SampleLevel(g_linear_wrap, uvA, 0);
                    float4 texMid   = g_soil_albedo_tex.SampleLevel(g_linear_wrap, uvB, 0);
                    float4 texMacro = g_soil_albedo_tex.SampleLevel(g_linear_wrap, uvM, 0);
                    float4 texNrm   = g_soil_normal_tex.SampleLevel(g_linear_wrap, uvA, 0);
                    float3 gN = normalize(float3((texNrm.x - 0.5) * 0.60, 1.0, (texNrm.y - 0.5) * 0.60));
                    float gNdotL = saturate(dot(gN, sDir));
                    float patchMix = smoothstep(0.28, 0.72, 0.55 * texMacro.r + 0.45 * texMid.g);
                    float3 loamCol = float3(0.145, 0.118, 0.088);
                    float3 mossCol = float3(0.102, 0.134, 0.075);
                    float3 detailMix = lerp(texFine.rgb, texMid.rgb, 0.35);
                    float3 baseGround = lerp(loamCol, mossCol, patchMix) * (0.62 + 0.76 * detailMix);
                    float3 skyAmb = evalSky(float3(0.0, 1.0, 0.0), sDir) * 0.42;
                    float3 sunCol = float3(1.06, 0.96, 0.83) * sun_dir.w * 1.15;
                    float3 litGround = baseGround * (skyAmb + sunCol * gNdotL * (0.28 + 0.72 * sh));
                    float fog = exp(-tFloor * 0.13);
                    radiance = lerp(evalSky(rayDir, sDir), litGround, fog);
                } else {
                    float dist2 = dot(fp.xz - float2(0.10, 0.10), fp.xz - float2(0.10, 0.10));
                    float fade = exp(-dist2 * 2.2);
                    float3 floorBg = lerp(float3(0.32, 0.34, 0.37), float3(0.44, 0.43, 0.41), fade);
                    radiance = floorBg * (0.42 + 0.58 * sh);
                }
            } else {
                radiance = evalSky(rayDir, sDir);
            }
        } else {
            radiance = evalSky(rayDir, sDir);
        }
    }

    // Phase 13 & 17: Crisp 3D world-space tool reticle projected onto the soil/grass surface
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT && tool_cursor.w > 0.001) {
        float3 hitP = ray.Origin + rayDir * q.CommittedRayT();
        float dRing = abs(length(hitP.xz - tool_cursor.xz) - tool_cursor.w);
        if (dRing < 0.0018) {
            float tm = fp_params.y;
            float3 rCol = (tm < 1.5) ? float3(0.95, 0.95, 0.98)       // Scissors: silver
                        : ((tm < 2.5) ? float3(0.85, 0.52, 0.22)      // Dig: warm brown
                        : ((tm < 3.5) ? float3(0.95, 0.78, 0.20)      // Trample: amber
                        : ((tm < 4.5) ? float3(0.25, 0.78, 0.98)      // Pour Water: cyan
                                      : float3(0.30, 0.95, 0.42))));  // Scatter Seeds: emerald
            float ringAlpha = smoothstep(0.0018, 0.0004, dRing) * 0.75;
            radiance = lerp(radiance, rCol, ringAlpha);
        }
    }

    // Phase 14: Overcast storm-cloud ambient darkening is handled physically in evalSky & sun attenuation above.

    if (any(isnan(radiance)) || any(isinf(radiance))) {
        radiance = float3(0, 0, 0);
    }
    float w = cam_forward.w;
    float3 prev = (w >= 0.999) ? float3(0, 0, 0) : g_accum[dtid.xy].rgb;
    if (any(isnan(prev)) || any(isinf(prev))) prev = radiance;
    float3 accum = lerp(prev, radiance, w);
    g_accum[dtid.xy] = float4(accum, 1.0);

    float3 mapped = acesToneMap(accum * max(gfx_params.x, 0.1));
    mapped = pow(saturate(mapped), 1.0 / 2.2);
    g_output[dtid.xy] = float4(mapped, 1.0);
}
