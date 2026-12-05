// GPU-Generated Live Procedural Textures (HLSL 6.6 Compute Shader)
// Mode 0: Lolium perenne botanical leaf micro-texture (parallel veins, midrib keel, epidermal cells, stomata)
// Mode 1: Live seamless Soil & Compost Mulch Albedo + Roughness (Loam / Sand / Clay + humus + drought cracks)
// Mode 2: Live seamless Soil Tangent-Space Normal + Micro-AO

cbuffer ProcTexParams : register(b0) {
    uint  width;
    uint  height;
    uint  tex_mode;      // 0 = Blade Micro, 1 = Soil Albedo, 2 = Soil Normal
    uint  soil_type;     // 0 = Loam, 1 = Sand, 2 = Clay
    float wetness;       // [0..1]
    float humus_level;   // [0..1]
    float litter_mulch;  // [0..1]
    float drought_cracks;// [0..1]
};

RWTexture2D<float4> g_out : register(u0);

float2 hash22Tile(float2 p, float period) {
    p = fmod(p + period * 100.0, period);
    float3 p3 = frac(float3(p.xyx) * float3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.xx + p3.yz) * p3.zy);
}

float hash21Tile(float2 p, float period) {
    p = fmod(p + period * 100.0, period);
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float valueNoiseTile(float2 uv, float period) {
    float2 p = uv * period;
    float2 i = floor(p);
    float2 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);

    float a = hash21Tile(i + float2(0, 0), period);
    float b = hash21Tile(i + float2(1, 0), period);
    float c = hash21Tile(i + float2(0, 1), period);
    float d = hash21Tile(i + float2(1, 1), period);
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float fbmTile(float2 uv, float basePeriod) {
    float v = 0.0;
    float a = 0.50;
    float p = basePeriod;
    [unroll]
    for (int k = 0; k < 6; ++k) {
        v += a * valueNoiseTile(uv, p);
        p *= 2.0;
        a *= 0.5;
    }
    return v;
}

// Tileable Voronoi returning (min_dist, edge_dist, cell_id_hash)
float3 voronoiTile(float2 uv, float period) {
    float2 p = uv * period;
    float2 n = floor(p);
    float2 f = frac(p);

    float md1 = 8.0;
    float md2 = 8.0;
    float cid = 0.0;

    [unroll]
    for (int j = -1; j <= 1; ++j) {
        [unroll]
        for (int i = -1; i <= 1; ++i) {
            float2 g = float2(float(i), float(j));
            float2 o = hash22Tile(n + g, period);
            float2 r = g + o - f;
            float d = dot(r, r);
            if (d < md1) {
                md2 = md1;
                md1 = d;
                cid = hash21Tile(n + g, period);
            } else if (d < md2) {
                md2 = d;
            }
        }
    }
    float d1 = sqrt(md1);
    float d2 = sqrt(md2);
    return float3(d1, d2 - d1, cid);
}

// Shared soil heightfield used by both Mode 1 (Albedo) and Mode 2 (Normal)
float evalSoilHeight(float2 uv, out float crackMask, out float pebbleMask, out float fiberMask) {
    float coarse = fbmTile(uv, 8.0);
    float med    = fbmTile(uv, 32.0);
    float fine   = fbmTile(uv, 160.0);

    float3 vorGrain = voronoiTile(uv, (soil_type == 1u) ? 128.0 : 64.0);
    float3 vorMicro = voronoiTile(uv + float2(0.19, 0.43), (soil_type == 1u) ? 256.0 : 144.0);
    float3 vorCrack = voronoiTile(uv, 10.0);

    pebbleMask = smoothstep(0.84, 0.94, vorGrain.z) * smoothstep(0.42, 0.14, vorGrain.x);
    float poreMask = smoothstep(0.92, 0.99, vorMicro.z) * smoothstep(0.32, 0.08, vorMicro.x);

    // Clay/drought Voronoi desiccation cracks
    float crackStrength = (soil_type == 2u) ? saturate(0.25 + 0.75 * drought_cracks) : (drought_cracks * 0.45);
    float crackWidth = lerp(0.014, 0.062, crackStrength);
    crackMask = (crackStrength > 0.08) ? (1.0 - smoothstep(0.0, crackWidth, vorCrack.y)) * crackStrength : 0.0;

    // Fine organic compost / mulch fibers from decomposing clippings
    float f1 = valueNoiseTile(float2(uv.x * 3.5 + coarse * 0.22, uv.y * 1.0), 64.0);
    float f2 = valueNoiseTile(float2(uv.x * 1.0, uv.y * 3.5 - coarse * 0.22), 64.0);
    fiberMask = smoothstep(0.70, 0.88, max(f1, f2)) * saturate(0.28 + humus_level * 0.65 + litter_mulch * 0.85);

    float h = 0.0;
    if (soil_type == 1u) {
        // Quartz sand: sharp multi-scale granular beads
        h = 0.28 * coarse + 0.36 * (1.0 - vorGrain.x) + 0.20 * (1.0 - vorMicro.x) + 0.16 * fine;
    } else if (soil_type == 2u) {
        // Heavy clay: dense platelets cut by deep desiccation cracks
        h = 0.42 * coarse + 0.24 * med + 0.16 * fine + 0.10 * (1.0 - vorMicro.x) - 0.58 * crackMask;
    } else {
        // Organic loam: rich crumbly aggregates + fine silt + organic fibers + root micro-pores
        h = 0.34 * coarse + 0.28 * (1.0 - vorGrain.x * 0.82) + 0.14 * (1.0 - vorMicro.x * 0.7) + 0.16 * fine + 0.12 * fiberMask - 0.32 * crackMask - 0.14 * poreMask;
    }
    h += pebbleMask * 0.24;
    return h;
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= width || dtid.y >= height) return;
    float2 uv = (float2(dtid.xy) + 0.5) / float2(width, height);

    if (tex_mode == 0u) {
        // -------------------------------------------------------------------
        // Mode 0: Procedural Lolium perenne Botanical Blade Micro-Texture
        // -------------------------------------------------------------------
        float u = uv.x; // 0 = left margin, 0.5 = central abaxial midrib keel, 1 = right margin
        float v = uv.y; // 0 = basal crown, 1 = blade tip

        // 13 parallel longitudinal vascular ribs (Lolium perenne prominent adaxial ribs) + glossy abaxial midrib keel
        float ribPhase = u * 13.0 * 6.2831853;
        float rib = 0.5 + 0.5 * cos(ribPhase);
        float ribSharp = pow(rib, 2.0);
        float ribSlope = -sin(ribPhase) * 0.55;

        float distMid = abs(u - 0.5);
        float midrib = exp(-distMid * distMid * 240.0);

        // Micro-serrated silica margins along u near 0 and 1
        float edgeBand = smoothstep(0.06, 0.0, min(u, 1.0 - u));
        float serration = (0.5 + 0.5 * sin(v * 280.0 * 6.2831853)) * edgeBand;

        // Elongated monocot epidermal cell brick lattice + fine transverse cross-veinlets
        float cellCols = 52.0;
        float cellRows = 160.0;
        float colIdx = floor(u * cellCols);
        float stagger = fmod(colIdx, 2.0) * 0.5;
        float2 cellUV = frac(float2(u * cellCols, v * cellRows + stagger));
        float seamU = smoothstep(0.0, 0.07, cellUV.x) * smoothstep(0.0, 0.07, 1.0 - cellUV.x);
        float seamV = smoothstep(0.0, 0.04, cellUV.y) * smoothstep(0.0, 0.04, 1.0 - cellUV.y);
        float cellWall = seamU * seamV;
        float crossVein = exp(-pow((frac(v * 32.0) - 0.5) * 14.0, 2.0)) * (1.0 - ribSharp) * 0.35;

        // Microscopic stomata pore rows flanking the vascular ribs
        float stomRow = smoothstep(0.22, 0.55, 1.0 - ribSharp);
        float2 stomUV = frac(float2(u * 26.0, v * 224.0)) - 0.5;
        float stomata = exp(-dot(stomUV * float2(2.6, 1.4), stomUV * float2(2.6, 1.4)) * 20.0) * stomRow;

        float microNoise = fbmTile(float2(u * 2.0, v * 10.0), 20.0);

        // R: albedo modulation (0.5 = 1.0x; veins & midrib slightly brighter, grooves & cell walls deeper green)
        float albedoMod = 0.88 + 0.18 * ribSharp + 0.14 * midrib + 0.05 * crossVein + 0.06 * serration
                        - 0.09 * (1.0 - cellWall) - 0.06 * stomata + 0.07 * (microNoise - 0.5);
        // G: epicuticular wax glossiness (highest on central midrib keel and parallel rib crests)
        float waxGloss = saturate(0.26 + 0.46 * ribSharp + 0.38 * midrib + 0.12 * serration - 0.20 * stomata);
        // B: transverse micro-normal X perturbation (0.5 = flat)
        float normX = saturate(0.5 + 0.38 * ribSlope + (u < 0.5 ? -0.24 : 0.24) * midrib);
        // A: translucency/SSS mask (inter-vein mesophyll transmits more sunlight than thick midrib)
        float sssMask = saturate(0.96 - 0.40 * midrib - 0.20 * ribSharp);

        g_out[dtid.xy] = float4(saturate(albedoMod * 0.5), waxGloss, normX, sssMask);
        return;
    }

    if (tex_mode == 1u) {
        // -------------------------------------------------------------------
        // Mode 1: Live Seamless Soil & Compost Mulch Detail Albedo + Roughness
        // -------------------------------------------------------------------
        float crackMask, pebbleMask, fiberMask;
        float h = evalSoilHeight(uv, crackMask, pebbleMask, fiberMask);
        float grainNoise = valueNoiseTile(uv, 128.0);

        // Neutral-centered detail color multiplier around (1.0, 1.0, 1.0) encoded as * 0.5
        float3 detail = float3(0.94, 0.92, 0.89) * (0.76 + 0.48 * saturate(h));

        if (soil_type == 1u) {
            // Quartz sand mineral speckle (warm quartz + dark mica grains)
            float sparkle = smoothstep(0.86, 0.98, grainNoise);
            detail = lerp(detail, float3(1.30, 1.24, 1.12), sparkle * 0.55);
        } else if (soil_type == 2u) {
            // Heavy clay reddish-umber micro-variation + deep dark desiccation cracks
            detail *= float3(1.04, 0.96, 0.92);
        } else {
            // Organic loam: dark humus aggregates + decaying compost mulch fibers
            float3 mulchFiber = lerp(float3(0.45, 0.34, 0.18), float3(0.24, 0.16, 0.09), humus_level);
            detail = lerp(detail, mulchFiber * 1.4, fiberMask * 0.55);
        }

        // Mineral pebbles & deep crack shadow
        detail = lerp(detail, float3(1.22, 1.16, 1.06), pebbleMask * 0.50);
        detail *= (1.0 - 0.72 * crackMask);

        // Micro-roughness (0 = glossy wet pore, 1 = rough dry aggregate)
        float rough = saturate(lerp(0.88, 0.36, wetness) + 0.12 * (grainNoise - 0.5) - 0.15 * pebbleMask + 0.15 * crackMask);

        g_out[dtid.xy] = float4(saturate(detail * 0.5), rough);
        return;
    }

    // -----------------------------------------------------------------------
    // Mode 2: Live Seamless Soil Tangent-Space Normal + Micro-AO
    // -----------------------------------------------------------------------
    float2 texel = float2(1.0 / float(width), 1.0 / float(height));
    float c0, p0, f0, cTmp, pTmp, fTmp;
    float hC = evalSoilHeight(uv, c0, p0, f0);
    float hL = evalSoilHeight(uv - float2(texel.x, 0.0), cTmp, pTmp, fTmp);
    float hR = evalSoilHeight(uv + float2(texel.x, 0.0), cTmp, pTmp, fTmp);
    float hD = evalSoilHeight(uv - float2(0.0, texel.y), cTmp, pTmp, fTmp);
    float hU = evalSoilHeight(uv + float2(0.0, texel.y), cTmp, pTmp, fTmp);

    float strength = (soil_type == 1u) ? 5.5 : ((soil_type == 2u) ? 6.5 : 4.8);
    float3 nrm = normalize(float3((hL - hR) * strength, (hD - hU) * strength, 1.0));
    float microAO = saturate(0.55 + 0.65 * hC - 0.45 * c0);

    g_out[dtid.xy] = float4(nrm * 0.5 + 0.5, microAO);
}
