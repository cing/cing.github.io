(function (globalScope) {
  "use strict";

  // ─── Per-Chain Palette (bright N-term -> dark C-term pairs) ───
  const CHAIN_PALETTE = [
    0x3498db, 0xe74c3c, 0x2ecc71, 0xf1c40f,
    0x9b59b6, 0x1abc9c, 0xe67e22, 0xecf0f1,
    0x1b6294, 0x992d22, 0x1a8046, 0xb8860b,
    0x5e2e78, 0x0e7c66, 0xa04000, 0x8f9ba6
  ];

  function unpackRgb(hex) {
    return [((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255];
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  // ─── Minimal 4x4 Matrix Math (Column-Major for WebGL) ───

  function mat4Perspective(out, fovY, aspect, near, far) {
    const f = 1.0 / Math.tan(fovY * 0.5);
    const nf = 1.0 / (near - far);
    out.fill(0);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  }

  function mat4LookAt(out, eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let zLen = Math.hypot(zx, zy, zz) || 1;
    zx /= zLen; zy /= zLen; zz /= zLen;

    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    let xLen = Math.hypot(xx, xy, xz) || 1;
    xx /= xLen; xy /= xLen; xz /= xLen;

    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;

    out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
    out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
    out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
    out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
    out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
    out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
    out[15] = 1;
    return out;
  }

  // ─── GLSL Shaders (WebGL2 / GLSL ES 300 es) ───

  const SPHERE_VS = `#version 300 es
  precision highp float;

  layout(location = 0) in vec2 aCorner;
  layout(location = 1) in vec4 aCenterRad; // world xyz, radius
  layout(location = 2) in vec4 aColorId;   // rgb, packed (chainId + tag)

  uniform mat4 uView;
  uniform mat4 uProj;

  out vec3 vCenterView;
  out vec3 vRayView;
  out float vRadius;
  out vec3 vColor;
  out float vId;

  void main() {
    vec3 centerView = (uView * vec4(aCenterRad.xyz, 1.0)).xyz;
    float r = aCenterRad.w;
    // True eye-facing billboard on front tangent plane perpendicular to camera-to-sphere ray.
    // Exact silhouette circle radius on this plane is r * sqrt((d - r) / (d + r)) < r at any screen corner.
    float d = max(length(centerView), r + 0.05);
    vec3 toEye = -centerView / d;
    vec3 ref = abs(toEye.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 right = normalize(cross(ref, toEye));
    vec3 up = cross(toEye, right);

    float pad = r * 1.08;
    vec3 quadView = centerView + toEye * r + (right * aCorner.x + up * aCorner.y) * pad;

    vCenterView = centerView;
    vRayView = quadView;
    vRadius = r;
    vColor = aColorId.rgb;
    vId = aColorId.a;
    gl_Position = uProj * vec4(quadView, 1.0);
  }`;

  const SPHERE_FS = `#version 300 es
  precision highp float;

  in vec3 vCenterView;
  in vec3 vRayView;
  in float vRadius;
  in vec3 vColor;
  in float vId;

  uniform mat4 uProj;

  layout(location = 0) out vec4 outColor;
  layout(location = 1) out vec4 outNormal;

  void main() {
    vec3 rd = normalize(vRayView);
    float b = dot(rd, vCenterView);
    float c = dot(vCenterView, vCenterView) - vRadius * vRadius;
    float disc = b * b - c;
    if (disc < 0.0) discard;

    float t = b - sqrt(disc);
    if (t <= 0.0) discard;

    vec3 hitPos = t * rd;
    vec3 normal = normalize(hitPos - vCenterView);

    vec4 clipPos = uProj * vec4(hitPos, 1.0);
    gl_FragDepth = 0.5 * (clipPos.z / clipPos.w) + 0.5;

    outColor = vec4(vColor, vId);
    outNormal = vec4(normal * 0.5 + 0.5, 1.0);
  }`;

  const CYL_VS = `#version 300 es
  precision highp float;

  layout(location = 0) in vec3 aBoxPos;    // x,y in [-1,1], z in [0,1]
  layout(location = 1) in vec4 aPosARad;   // world pos A, radius
  layout(location = 2) in vec4 aPosBTag;   // world pos B, id/tag
  layout(location = 3) in vec3 aColor;

  uniform mat4 uView;
  uniform mat4 uProj;

  out vec3 vA;
  out vec3 vAxis;
  out float vLen;
  out float vRad;
  out vec3 vRayView;
  out vec3 vColor;
  out float vTag;

  void main() {
    vec3 aV = (uView * vec4(aPosARad.xyz, 1.0)).xyz;
    vec3 bV = (uView * vec4(aPosBTag.xyz, 1.0)).xyz;
    vec3 ab = bV - aV;
    float len = length(ab);
    vec3 axis = len > 1e-6 ? ab / len : vec3(0.0, 0.0, 1.0);

    vec3 ref = abs(axis.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 right = normalize(cross(axis, ref));
    vec3 up = cross(axis, right);

    float r = aPosARad.w;
    float rPad = r * 1.12;
    vec3 worldBox = aV + axis * (aBoxPos.z * len) + right * (aBoxPos.x * rPad) + up * (aBoxPos.y * rPad);

    vA = aV;
    vAxis = axis;
    vLen = len;
    vRad = r;
    vRayView = worldBox;
    vColor = aColor;
    vTag = aPosBTag.w;

    gl_Position = uProj * vec4(worldBox, 1.0);
  }`;

  const CYL_FS = `#version 300 es
  precision highp float;

  in vec3 vA;
  in vec3 vAxis;
  in float vLen;
  in float vRad;
  in vec3 vRayView;
  in vec3 vColor;
  in float vTag;

  uniform mat4 uProj;

  layout(location = 0) out vec4 outColor;
  layout(location = 1) out vec4 outNormal;

  void main() {
    if (vLen < 1e-5) discard;
    vec3 rd = normalize(vRayView);
    vec3 ro = -vA;

    float rdA = dot(rd, vAxis);
    float roA = dot(ro, vAxis);
    vec3 rdP = rd - rdA * vAxis;
    vec3 roP = ro - roA * vAxis;

    float qa = dot(rdP, rdP);
    if (qa < 1e-8) discard;
    float qb = dot(roP, rdP);
    float qc = dot(roP, roP) - vRad * vRad;
    float disc = qb * qb - qa * qc;
    if (disc < 0.0) discard;

    float t = (-qb - sqrt(disc)) / qa;
    if (t <= 0.0) discard;

    vec3 hitPos = t * rd;
    vec3 rel = hitPos - vA;
    float h = dot(rel, vAxis);
    if (h < 0.0 || h > vLen) discard;

    vec3 normal = normalize(rel - h * vAxis);
    vec4 clipPos = uProj * vec4(hitPos, 1.0);
    gl_FragDepth = 0.5 * (clipPos.z / clipPos.w) + 0.5;

    outColor = vec4(vColor, vTag);
    outNormal = vec4(normal * 0.5 + 0.5, 0.5);
  }`;

  const FULLSCREEN_VS = `#version 300 es
  precision highp float;
  out vec2 vUv;
  void main() {
    // Fullscreen triangle covering NDC [-1, 1]
    vec2 pos = vec2((gl_VertexID & 1) << 2, (gl_VertexID & 2) << 1) - 1.0;
    vUv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
  }`;

  // Half-resolution SSAO pass (16 hemisphere samples, golden-angle spiral)
  const SSAO_FS = `#version 300 es
  precision highp float;

  in vec2 vUv;
  uniform sampler2D uDepthTex;
  uniform sampler2D uNormalTex;
  uniform mat4 uProj;
  uniform float uNear;
  uniform float uFar;
  uniform vec2 uTanHalfFov; // (tan(fovX/2), tan(fovY/2))

  out vec4 outAo;

  float linearizeDepth(float d) {
    float z = d * 2.0 - 1.0;
    return (2.0 * uNear * uFar) / (uFar + uNear - z * (uFar - uNear));
  }

  vec3 viewPosFromDepth(vec2 uv, float depth) {
    float linZ = linearizeDepth(depth);
    vec2 ndc = uv * 2.0 - 1.0;
    return vec3(ndc * uTanHalfFov * linZ, -linZ);
  }

  // Interleaved gradient noise (fast, low-discrepancy, no texture lookup)
  float ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
  }

  void main() {
    float depth = texture(uDepthTex, vUv).r;
    if (depth >= 0.9999) {
      outAo = vec4(1.0);
      return;
    }

    vec3 pos = viewPosFromDepth(vUv, depth);
    vec3 normal = normalize(texture(uNormalTex, vUv).xyz * 2.0 - 1.0);

    // Build TBN oriented with pixel noise
    float angle = ign(gl_FragCoord.xy) * 6.2831853;
    vec3 randDir = vec3(cos(angle), sin(angle), 0.0);
    vec3 tangent = normalize(randDir - normal * dot(randDir, normal));
    vec3 bitangent = cross(normal, tangent);

    float radius = 0.72; // nm (~1.5 MARTINI bead diameters)
    float bias = 0.035;
    float occ = 0.0;

    const int SAMPLES = 16;
    for (int i = 0; i < SAMPLES; i++) {
      float fi = float(i);
      float frac = (fi + 0.5) / float(SAMPLES);
      float r = sqrt(frac) * radius;
      float theta = fi * 2.39996323; // golden angle
      float zH = sqrt(max(0.04, 1.0 - frac * 0.85));
      float xyH = sqrt(max(0.0, 1.0 - zH * zH));

      vec3 localDir = vec3(cos(theta) * xyH, sin(theta) * xyH, zH);
      vec3 samplePos = pos + (tangent * localDir.x + bitangent * localDir.y + normal * localDir.z) * r;

      vec4 offset = uProj * vec4(samplePos, 1.0);
      vec2 sampleUv = (offset.xy / offset.w) * 0.5 + 0.5;
      if (sampleUv.x < 0.0 || sampleUv.x > 1.0 || sampleUv.y < 0.0 || sampleUv.y > 1.0) continue;

      float sampleDepth = texture(uDepthTex, sampleUv).r;
      if (sampleDepth >= 0.9999) continue;
      float sampleZ = -linearizeDepth(sampleDepth);

      float rangeCheck = smoothstep(0.0, 1.0, radius / max(0.001, abs(pos.z - sampleZ)));
      occ += (sampleZ >= samplePos.z + bias ? 1.0 : 0.0) * rangeCheck;
    }

    float ao = 1.0 - (occ / float(SAMPLES));
    outAo = vec4(ao, ao, ao, 1.0);
  }`;

  // Full-resolution Composite: Depth-aware bilateral SSAO + Illustrative Ink Outlines + Goodsell Shading
  const COMPOSITE_FS = `#version 300 es
  precision highp float;

  in vec2 vUv;
  uniform sampler2D uColorTex;
  uniform sampler2D uNormalTex;
  uniform sampler2D uDepthTex;
  uniform sampler2D uSsaoTex;
  uniform vec2 uInvRes;
  uniform vec2 uInvAoRes;
  uniform float uNear;
  uniform float uFar;

  out vec4 fragColor;

  float linearizeDepth(float d) {
    float z = d * 2.0 - 1.0;
    return (2.0 * uNear * uFar) / (uFar + uNear - z * (uFar - uNear));
  }

  vec3 backgroundColor(vec2 uv) {
    // Matches styles.css radial dark backdrop
    vec2 d = (uv - vec2(0.22, 0.80)) * vec2(1.2, 1.0);
    float r = clamp(length(d), 0.0, 1.25);
    vec3 c0 = vec3(0.068, 0.112, 0.215);
    vec3 c1 = vec3(0.024, 0.032, 0.052);
    vec3 c2 = vec3(0.015, 0.020, 0.036);
    return mix(mix(c0, c1, smoothstep(0.0, 0.62, r)), c2, smoothstep(0.55, 1.2, r));
  }

  void main() {
    float depth = texture(uDepthTex, vUv).r;
    vec3 bg = backgroundColor(vUv);

    if (depth >= 0.9999) {
      // Check immediate silhouette edge so outer ink outline wraps cleanly onto background
      float dL = texture(uDepthTex, vUv + vec2(-uInvRes.x, 0.0)).r;
      float dR = texture(uDepthTex, vUv + vec2( uInvRes.x, 0.0)).r;
      float dU = texture(uDepthTex, vUv + vec2(0.0,  uInvRes.y)).r;
      float dD = texture(uDepthTex, vUv + vec2(0.0, -uInvRes.y)).r;
      float minD = min(min(dL, dR), min(dU, dD));
      if (minD < 0.9999) {
        fragColor = vec4(vec3(0.02, 0.025, 0.04), 1.0);
      } else {
        fragColor = vec4(bg, 1.0);
      }
      return;
    }

    vec4 colId = texture(uColorTex, vUv);
    vec3 albedo = colId.rgb;
    float idC = colId.a;
    vec3 normal = normalize(texture(uNormalTex, vUv).xyz * 2.0 - 1.0);
    float linZ = linearizeDepth(depth);

    // 1. Bilateral 3x3 blur of half-res SSAO to keep edges razor-sharp
    float aoSum = 0.0;
    float wSum = 0.0;
    for (int ox = -1; ox <= 1; ox++) {
      for (int oy = -1; oy <= 1; oy++) {
        vec2 suv = vUv + vec2(float(ox), float(oy)) * uInvAoRes * 1.1;
        float sd = texture(uDepthTex, suv).r;
        float sLinZ = sd < 0.9999 ? linearizeDepth(sd) : uFar;
        float w = exp(-abs(linZ - sLinZ) * 4.5);
        aoSum += texture(uSsaoTex, suv).r * w;
        wSum += w;
      }
    }
    float ao = clamp(aoSum / max(wSum, 1e-4), 0.0, 1.0);
    ao = mix(0.38, 1.0, pow(ao, 1.35));

    // 2. Illustrative ink outlines (depth + normal + chain-ID discontinuity)
    vec2 offs[4] = vec2[4](
      vec2(-uInvRes.x, 0.0), vec2(uInvRes.x, 0.0),
      vec2(0.0, -uInvRes.y), vec2(0.0, uInvRes.y)
    );
    float depthEdge = 0.0;
    float normalEdge = 0.0;
    float idEdge = 0.0;
    for (int i = 0; i < 4; i++) {
      vec2 nuv = vUv + offs[i];
      float nd = texture(uDepthTex, nuv).r;
      float nLinZ = nd < 0.9999 ? linearizeDepth(nd) : (linZ + 2.0);
      // Only draw dark outline on the FOREGROUND side of a depth jump
      depthEdge = max(depthEdge, max(0.0, nLinZ - linZ));

      vec3 nn = normalize(texture(uNormalTex, nuv).xyz * 2.0 - 1.0);
      normalEdge = max(normalEdge, 1.0 - max(0.0, dot(normal, nn)));

      float nid = texture(uColorTex, nuv).a;
      if (abs(nid - idC) > 0.02 && nLinZ >= linZ - 0.05) {
        idEdge = 1.0;
      }
    }

    float outlineDepth = smoothstep(0.18, 0.42, depthEdge);
    float outlineNorm = smoothstep(0.45, 0.85, normalEdge) * 0.45;
    float outlineId = idEdge * 0.55;
    float outline = clamp(max(outlineDepth, max(outlineNorm, outlineId)), 0.0, 0.92);

    // 3. Goodsell-inspired illustrative shading (soft key + gentle rim + SSAO)
    vec3 lightDir = normalize(vec3(-0.35, 0.65, 0.70));
    float wrapDiffuse = clamp((dot(normal, lightDir) + 0.55) / 1.55, 0.0, 1.0);
    float light = mix(0.76, 1.08, wrapDiffuse);

    // Subtle cool rim highlight for 3D depth separation
    float rim = pow(1.0 - max(0.0, normal.z), 3.0) * 0.14;

    vec3 shaded = albedo * light * ao + vec3(0.55, 0.72, 0.95) * rim * ao;

    // Subtle atmospheric depth cue so foreground helices pop clearly
    float depthFog = clamp((linZ - 11.0) / 16.0, 0.0, 0.32);
    shaded = mix(shaded, bg, depthFog);

    // Apply dark ink outline
    vec3 inkColor = vec3(0.025, 0.032, 0.048);
    vec3 finalCol = mix(shaded, inkColor, outline);

    fragColor = vec4(finalCol, 1.0);
  }`;

  // ─── WebGL2 Helpers ───

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error("Shader compile failed: " + log);
    }
    return sh;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog);
      gl.deleteProgram(prog);
      throw new Error("Program link failed: " + log);
    }
    return prog;
  }

  function createTexture(gl, internalFormat, width, height, format, type, filter) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, width, height, 0, format, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);
    return tex;
  }

  // ─── Lightweight Custom WebGL2 Illustrative Renderer ───

  class MolRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      const gl = canvas.getContext("webgl2", {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        powerPreference: "high-performance",
        preserveDrawingBuffer: false
      });
      if (!gl) throw new Error("WebGL2 is not supported in this browser.");
      this.gl = gl;

      // Programs
      this.sphereProg = createProgram(gl, SPHERE_VS, SPHERE_FS);
      this.cylProg = createProgram(gl, CYL_VS, CYL_FS);
      this.ssaoProg = createProgram(gl, FULLSCREEN_VS, SSAO_FS);
      this.compProg = createProgram(gl, FULLSCREEN_VS, COMPOSITE_FS);

      // Uniform locations
      this.uSphere = {
        view: gl.getUniformLocation(this.sphereProg, "uView"),
        proj: gl.getUniformLocation(this.sphereProg, "uProj")
      };
      this.uCyl = {
        view: gl.getUniformLocation(this.cylProg, "uView"),
        proj: gl.getUniformLocation(this.cylProg, "uProj")
      };
      this.uSsao = {
        depthTex: gl.getUniformLocation(this.ssaoProg, "uDepthTex"),
        normalTex: gl.getUniformLocation(this.ssaoProg, "uNormalTex"),
        proj: gl.getUniformLocation(this.ssaoProg, "uProj"),
        near: gl.getUniformLocation(this.ssaoProg, "uNear"),
        far: gl.getUniformLocation(this.ssaoProg, "uFar"),
        tanHalfFov: gl.getUniformLocation(this.ssaoProg, "uTanHalfFov")
      };
      this.uComp = {
        colorTex: gl.getUniformLocation(this.compProg, "uColorTex"),
        normalTex: gl.getUniformLocation(this.compProg, "uNormalTex"),
        depthTex: gl.getUniformLocation(this.compProg, "uDepthTex"),
        ssaoTex: gl.getUniformLocation(this.compProg, "uSsaoTex"),
        invRes: gl.getUniformLocation(this.compProg, "uInvRes"),
        invAoRes: gl.getUniformLocation(this.compProg, "uInvAoRes"),
        near: gl.getUniformLocation(this.compProg, "uNear"),
        far: gl.getUniformLocation(this.compProg, "uFar")
      };

      // Preallocated instance capacities (grow dynamically only if needed)
      this.maxSpheres = 1024;
      this.maxCyls = 2048;
      this.sphereFloats = new Float32Array(this.maxSpheres * 8);
      this.cylFloats = new Float32Array(this.maxCyls * 11);
      this.sphereCount = 0;
      this.cylCount = 0;
      this.staticSphereCount = 0;
      this.staticCylCount = 0;

      // Static per-bead color/radius cache (rebuilt only on topology change / reseed)
      this._cachedTopologyN = -1;
      this._beadColors = new Float32Array(0);
      this._beadRadii = new Float32Array(0);
      this._beadIds = new Float32Array(0);
      this._bondColors = new Float32Array(0);
      this._bondRadii = new Float32Array(0);
      this._bondTags = new Float32Array(0);

      // Camera state (starts at a flattering 3/4 front view of the skull & glasses)
      this.yaw = 0.28;
      this.pitch = 0.08;
      this.distance = 15.6;
      this.targetDistance = 15.6;
      this.fovY = 38 * Math.PI / 180;
      this.near = 0.5;
      this.far = 65.0;
      this.autoOrbit = true;
      this._orbitPhase = 0;
      this.isDragging = false;
      this._lastPointerX = 0;
      this._lastPointerY = 0;
      this._smoothCom = new Float64Array(3);
      this._comInitialized = false;

      this.viewMat = new Float32Array(16);
      this.projMat = new Float32Array(16);
      this._eye = new Float64Array(3);
      this._target = new Float64Array(3);
      this._up = [0, 1, 0];

      // Framebuffers
      this.width = 1;
      this.height = 1;
      this.aoWidth = 1;
      this.aoHeight = 1;
      this.gFbo = null;
      this.aoFbo = null;
      this.colorTex = null;
      this.normalTex = null;
      this.depthTex = null;
      this.ssaoTex = null;

      this._initGeometry();
      this._initInteraction();
      this.resize();
    }

    _initGeometry() {
      const gl = this.gl;

      // 1. Sphere billboard VAO (4 vertices, triangle strip)
      this.sphereVao = gl.createVertexArray();
      gl.bindVertexArray(this.sphereVao);

      const quadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      this.sphereInstBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sphereInstBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.sphereFloats.byteLength, gl.DYNAMIC_DRAW);
      // aCenterRad (loc 1)
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 0);
      gl.vertexAttribDivisor(1, 1);
      // aColorId (loc 2)
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 32, 16);
      gl.vertexAttribDivisor(2, 1);

      // 2. Cylinder unit-box VAO (8 vertices, 36 indices)
      this.cylVao = gl.createVertexArray();
      gl.bindVertexArray(this.cylVao);

      const boxVerts = new Float32Array([
        -1, -1, 0,  1, -1, 0,  1, 1, 0,  -1, 1, 0,
        -1, -1, 1,  1, -1, 1,  1, 1, 1,  -1, 1, 1
      ]);
      const boxIdx = new Uint16Array([
        0, 2, 1, 0, 3, 2, // z=0 cap
        4, 5, 6, 4, 6, 7, // z=1 cap
        0, 1, 5, 0, 5, 4, // bottom
        2, 3, 7, 2, 7, 6, // top
        1, 2, 6, 1, 6, 5, // right
        3, 0, 4, 3, 4, 7  // left
      ]);

      const cylBoxBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, cylBoxBuf);
      gl.bufferData(gl.ARRAY_BUFFER, boxVerts, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      const cylIdxBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, cylIdxBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, boxIdx, gl.STATIC_DRAW);

      this.cylInstBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.cylInstBuf);
      gl.bufferData(gl.ARRAY_BUFFER, this.cylFloats.byteLength, gl.DYNAMIC_DRAW);
      // aPosARad (loc 1)
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 44, 0);
      gl.vertexAttribDivisor(1, 1);
      // aPosBTag (loc 2)
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 44, 16);
      gl.vertexAttribDivisor(2, 1);
      // aColor (loc 3)
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 44, 32);
      gl.vertexAttribDivisor(3, 1);

      // 3. Empty VAO for fullscreen passes
      this.emptyVao = gl.createVertexArray();
      gl.bindVertexArray(null);
    }

    _initInteraction() {
      const canvas = this.canvas;
      canvas.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        this.isDragging = true;
        this.autoOrbit = false;
        this._lastPointerX = e.clientX;
        this._lastPointerY = e.clientY;
        canvas.setPointerCapture(e.pointerId);
      });

      canvas.addEventListener("pointermove", (e) => {
        if (!this.isDragging) return;
        const dx = e.clientX - this._lastPointerX;
        const dy = e.clientY - this._lastPointerY;
        this._lastPointerX = e.clientX;
        this._lastPointerY = e.clientY;
        this.yaw -= dx * 0.0065;
        this.pitch = Math.max(-1.35, Math.min(1.35, this.pitch + dy * 0.0065));
      });

      const endDrag = (e) => {
        if (!this.isDragging) return;
        this.isDragging = false;
        try { canvas.releasePointerCapture(e.pointerId); } catch (_) {}
      };
      canvas.addEventListener("pointerup", endDrag);
      canvas.addEventListener("pointercancel", endDrag);

      canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.001);
        this.targetDistance = Math.max(6.5, Math.min(28.0, this.targetDistance * factor));
      }, { passive: false });
    }

    resize() {
      const gl = this.gl;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(2, Math.floor(this.canvas.clientWidth * dpr));
      const h = Math.max(2, Math.floor(this.canvas.clientHeight * dpr));
      if (w === this.width && h === this.height && this.gFbo) return;

      this.width = w;
      this.height = h;
      this.canvas.width = w;
      this.canvas.height = h;
      this.aoWidth = Math.max(2, Math.floor(w * 0.5));
      this.aoHeight = Math.max(2, Math.floor(h * 0.5));

      // Clean up old FBOs/textures
      if (this.gFbo) gl.deleteFramebuffer(this.gFbo);
      if (this.aoFbo) gl.deleteFramebuffer(this.aoFbo);
      if (this.colorTex) gl.deleteTexture(this.colorTex);
      if (this.normalTex) gl.deleteTexture(this.normalTex);
      if (this.depthTex) gl.deleteTexture(this.depthTex);
      if (this.ssaoTex) gl.deleteTexture(this.ssaoTex);

      // G-Buffer FBO (zero extensions needed — pure WebGL2 core formats)
      this.colorTex = createTexture(gl, gl.RGBA8, w, h, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST);
      this.normalTex = createTexture(gl, gl.RGBA8, w, h, gl.RGBA, gl.UNSIGNED_BYTE, gl.NEAREST);
      this.depthTex = createTexture(gl, gl.DEPTH_COMPONENT24, w, h, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, gl.NEAREST);

      this.gFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.gFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.colorTex, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.normalTex, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.depthTex, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);

      // Half-res SSAO FBO
      this.ssaoTex = createTexture(gl, gl.RGBA8, this.aoWidth, this.aoHeight, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR);
      this.aoFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.aoFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.ssaoTex, 0);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0]);

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    // Build static colors, true MARTINI radii, and bond styling once per reseed
    syncTopology(sim) {
      const gl = this.gl;
      const ns = sim.nanostructure;
      const sN = ns ? ns.nBeads : 0;
      const sB = ns ? ns.nBonds : 0;
      const N = sim.nBeads;
      const nB = sim.nVisBonds;
      const totN = sN + N;
      const totB = sB + nB;
      this._comInitialized = false;
      this.staticSphereCount = sN;
      this.staticCylCount = sB;

      if (totN > this.maxSpheres) {
        this.maxSpheres = Math.max(totN, this.maxSpheres * 2);
        this.sphereFloats = new Float32Array(this.maxSpheres * 8);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.sphereInstBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.sphereFloats.byteLength, gl.DYNAMIC_DRAW);
      }
      if (totB > this.maxCyls) {
        this.maxCyls = Math.max(totB, this.maxCyls * 2);
        this.cylFloats = new Float32Array(this.maxCyls * 11);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.cylInstBuf);
        gl.bufferData(gl.ARRAY_BUFFER, this.cylFloats.byteLength, gl.DYNAMIC_DRAW);
      }

      // Pack and upload static carbon nanostructure instances ONCE at indices [0..sN-1] and [0..sB-1]
      if (ns && sN > 0) {
        const sBuf = this.sphereFloats;
        const nPos = ns.pos;
        const nRad = ns.radii;
        const nCol = ns.colors;
        const nId = ns.ids;
        for (let i = 0; i < sN; i++) {
          const i3 = i * 3;
          const o = i * 8;
          sBuf[o] = nPos[i3];
          sBuf[o + 1] = nPos[i3 + 1];
          sBuf[o + 2] = nPos[i3 + 2];
          sBuf[o + 3] = nRad[i];
          sBuf[o + 4] = nCol[i3];
          sBuf[o + 5] = nCol[i3 + 1];
          sBuf[o + 6] = nCol[i3 + 2];
          sBuf[o + 7] = nId[i];
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, this.sphereInstBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, sBuf.subarray(0, sN * 8));

        const cBuf = this.cylFloats;
        const bI = ns.bondI, bJ = ns.bondJ;
        const bRad = ns.bondRadii, bCol = ns.bondColors, bTag = ns.bondTags;
        for (let k = 0; k < sB; k++) {
          const i3 = bI[k] * 3;
          const j3 = bJ[k] * 3;
          const o = k * 11;
          cBuf[o] = nPos[i3];
          cBuf[o + 1] = nPos[i3 + 1];
          cBuf[o + 2] = nPos[i3 + 2];
          cBuf[o + 3] = bRad[k];
          cBuf[o + 4] = nPos[j3];
          cBuf[o + 5] = nPos[j3 + 1];
          cBuf[o + 6] = nPos[j3 + 2];
          cBuf[o + 7] = bTag[k];
          cBuf[o + 8] = bCol[k * 3];
          cBuf[o + 9] = bCol[k * 3 + 1];
          cBuf[o + 10] = bCol[k * 3 + 2];
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, this.cylInstBuf);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, cBuf.subarray(0, sB * 11));
      }

      this._beadColors = new Float32Array(N * 3);
      this._beadRadii = new Float32Array(N);
      this._beadIds = new Float32Array(N);

      for (let i = 0; i < N; i++) {
        const c = sim.chainIdx[i];
        const bright = unpackRgb(CHAIN_PALETTE[c % 8]);
        const dark = unpackRgb(CHAIN_PALETTE[(c % 8) + 8]);
        const t = sim.gradT[i];

        let r = lerp(bright[0], dark[0], t);
        let g = lerp(bright[1], dark[1], t);
        let b = lerp(bright[2], dark[2], t);

        // Subtle visual differentiation: backbone beads slightly brighter/cleaner,
        // sidechains slightly deeper/richer so helices and sheets read immediately
        if (sim.isBB[i]) {
          r = Math.min(1, r * 1.08 + 0.04);
          g = Math.min(1, g * 1.08 + 0.04);
          b = Math.min(1, b * 1.08 + 0.04);
        } else {
          r *= 0.92;
          g *= 0.92;
          b *= 0.92;
        }

        this._beadColors[i * 3] = r;
        this._beadColors[i * 3 + 1] = g;
        this._beadColors[i * 3 + 2] = b;

        // Authentic MARTINI 3 3-tier bead radii (Regular 4:1, Small 3:1, Tiny 2:1)
        // matched harmoniously to the skull's SC5 (~0.149 nm) & TC5 glasses (~0.125 nm) beads
        const sc = sim.sizeClass ? sim.sizeClass[i] : (sim.isSmall[i] ? 1 : 0);
        if (sc === 2) {
          this._beadRadii[i] = 0.118; // Tiny (T) beads: PHE/TYR/TRP/HIS aromatic rings (sigma = 0.34 nm)
        } else if (sc === 1) {
          this._beadRadii[i] = sim.isBB[i] ? 0.142 : 0.146; // Small (S) beads: GLY/PRO BB, VAL/SER/THR/ASP/LYS/ARG (sigma = 0.41 nm)
        } else {
          this._beadRadii[i] = sim.isBB[i] ? 0.156 : 0.166; // Regular (R) beads: BB, LEU/ILE/MET/GLU/GLN (sigma = 0.47 nm)
        }

        // Pack chain index into alpha channel for inter-chain outline crispness (offset past static IDs)
        this._beadIds[i] = ((c % 14) + 4) / 20.0;
      }

      this._bondColors = new Float32Array(nB * 3);
      this._bondRadii = new Float32Array(nB);
      this._bondTags = new Float32Array(nB);

      for (let k = 0; k < nB; k++) {
        const bi = sim.visBondI[k];
        if (sim.visBondIsBB[k]) {
          // Crisp white backbone cylinders (matching classic cing.net aesthetic)
          this._bondColors[k * 3] = 0.94;
          this._bondColors[k * 3 + 1] = 0.96;
          this._bondColors[k * 3 + 2] = 0.99;
          this._bondRadii[k] = 0.064;
          this._bondTags[k] = 0.95;
        } else {
          // Sidechain covalent connectors (sleeker sticks on Tiny aromatic rings for crisp ring silhouettes)
          const bj = sim.visBondJ[k];
          const isTinyBond = sim.sizeClass && (sim.sizeClass[bi] === 2 || sim.sizeClass[bj] === 2);
          this._bondColors[k * 3] = Math.min(1, this._beadColors[bi * 3] * 0.85 + 0.18);
          this._bondColors[k * 3 + 1] = Math.min(1, this._beadColors[bi * 3 + 1] * 0.85 + 0.18);
          this._bondColors[k * 3 + 2] = Math.min(1, this._beadColors[bi * 3 + 2] * 0.85 + 0.18);
          this._bondRadii[k] = isTinyBond ? 0.042 : 0.050;
          this._bondTags[k] = this._beadIds[bi];
        }
      }

      this.sphereCount = totN;
      this.cylCount = totB;
    }

    render(sim, dtSec) {
      const gl = this.gl;
      this.resize();

      const hasAnchor = this.staticSphereCount > 0;
      const stepDt = Math.min(0.05, dtSec || 0.016);

      // Update camera orbit & smooth zoom
      if (this.autoOrbit && !this.isDragging) {
        if (hasAnchor) {
          // Gentle front-facing 3D parallax sway so skull & green glasses always face forward
          this._orbitPhase += 0.24 * stepDt;
          this.yaw = 0.18 + 0.48 * Math.sin(this._orbitPhase);
          this.pitch = 0.07 + 0.06 * Math.sin(this._orbitPhase * 0.7);
        } else {
          this.yaw += 0.045 * stepDt;
        }
      }
      this.distance += (this.targetDistance - this.distance) * 0.14;

      // Anchor camera on origin when skull nanostructure is present; else smoothly track peptide COM
      const N = sim.nBeads;
      const pos = sim.pos;
      let cx = 0, cy = 0, cz = 0;
      if (!hasAnchor) {
        let sx = 0, sy = 0, sz = 0;
        for (let i = 0; i < N; i++) {
          const i3 = i * 3;
          sx += pos[i3]; sy += pos[i3 + 1]; sz += pos[i3 + 2];
        }
        const invN = N > 0 ? 1.0 / N : 0;
        const comX = sx * invN, comY = sy * invN, comZ = sz * invN;
        if (!this._comInitialized) {
          this._smoothCom[0] = comX; this._smoothCom[1] = comY; this._smoothCom[2] = comZ;
          this._comInitialized = true;
        } else {
          this._smoothCom[0] += (comX - this._smoothCom[0]) * 0.08;
          this._smoothCom[1] += (comY - this._smoothCom[1]) * 0.08;
          this._smoothCom[2] += (comZ - this._smoothCom[2]) * 0.08;
        }
        cx = this._smoothCom[0]; cy = this._smoothCom[1]; cz = this._smoothCom[2];
      }

      // Pack dynamic peptide sphere instances after static nanostructure slice
      const sN = this.staticSphereCount;
      const sB = this.staticCylCount;
      const sBuf = this.sphereFloats;
      const bCol = this._beadColors;
      const bRad = this._beadRadii;
      const bId = this._beadIds;
      for (let i = 0; i < N; i++) {
        const i3 = i * 3;
        const o = (sN + i) * 8;
        sBuf[o] = pos[i3] - cx;
        sBuf[o + 1] = pos[i3 + 1] - cy;
        sBuf[o + 2] = pos[i3 + 2] - cz;
        sBuf[o + 3] = bRad[i];
        sBuf[o + 4] = bCol[i3];
        sBuf[o + 5] = bCol[i3 + 1];
        sBuf[o + 6] = bCol[i3 + 2];
        sBuf[o + 7] = bId[i];
      }

      // Pack dynamic peptide cylinder instances after static nanostructure slice
      const nB = sim.nVisBonds;
      const cBuf = this.cylFloats;
      const vbI = sim.visBondI;
      const vbJ = sim.visBondJ;
      const bondCol = this._bondColors;
      const bondRad = this._bondRadii;
      const bondTag = this._bondTags;
      for (let k = 0; k < nB; k++) {
        const i3 = vbI[k] * 3;
        const j3 = vbJ[k] * 3;
        const o = (sB + k) * 11;
        cBuf[o] = pos[i3] - cx;
        cBuf[o + 1] = pos[i3 + 1] - cy;
        cBuf[o + 2] = pos[i3 + 2] - cz;
        cBuf[o + 3] = bondRad[k];
        cBuf[o + 4] = pos[j3] - cx;
        cBuf[o + 5] = pos[j3 + 1] - cy;
        cBuf[o + 6] = pos[j3 + 2] - cz;
        cBuf[o + 7] = bondTag[k];
        cBuf[o + 8] = bondCol[k * 3];
        cBuf[o + 9] = bondCol[k * 3 + 1];
        cBuf[o + 10] = bondCol[k * 3 + 2];
      }

      // Upload ONLY the dynamic peptide slice (static skull buffer stays resident on GPU!)
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sphereInstBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, sN * 32, sBuf.subarray(sN * 8, (sN + N) * 8));
      gl.bindBuffer(gl.ARRAY_BUFFER, this.cylInstBuf);
      gl.bufferSubData(gl.ARRAY_BUFFER, sB * 44, cBuf.subarray(sB * 11, (sB + nB) * 11));

      // Compute View & Projection matrices
      const aspect = this.width / this.height;
      mat4Perspective(this.projMat, this.fovY, aspect, this.near, this.far);

      const cosP = Math.cos(this.pitch);
      const sinP = Math.sin(this.pitch);
      const cosY = Math.cos(this.yaw);
      const sinY = Math.sin(this.yaw);

      // Slight horizontal framing offset on desktop so ensemble sits balanced beside left HUD card
      const hudOffsetWorld = aspect > 1.25 ? -1.15 : 0.0;
      const rightX = cosY;
      const rightZ = -sinY;
      this._target[0] = rightX * hudOffsetWorld;
      this._target[1] = 0;
      this._target[2] = rightZ * hudOffsetWorld;

      this._eye[0] = this._target[0] + this.distance * cosP * sinY;
      this._eye[1] = this._target[1] + this.distance * sinP;
      this._eye[2] = this._target[2] + this.distance * cosP * cosY;

      mat4LookAt(this.viewMat, this._eye, this._target, this._up);

      // ─── PASS 1: G-Buffer (Spheres + Cylinders with exact gl_FragDepth) ───
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.gFbo);
      gl.viewport(0, 0, this.width, this.height);
      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.depthFunc(gl.LESS);
      gl.disable(gl.BLEND);
      gl.disable(gl.CULL_FACE);

      gl.clearBufferfv(gl.COLOR, 0, [0, 0, 0, 0]);
      gl.clearBufferfv(gl.COLOR, 1, [0.5, 0.5, 1.0, 0]);
      gl.clearBufferfv(gl.DEPTH, 0, [1.0]);

      // Draw instanced spheres (static nanostructure + dynamic peptides in 1 call)
      gl.useProgram(this.sphereProg);
      gl.uniformMatrix4fv(this.uSphere.view, false, this.viewMat);
      gl.uniformMatrix4fv(this.uSphere.proj, false, this.projMat);
      gl.bindVertexArray(this.sphereVao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, sN + N);

      // Draw instanced cylinders (static carbon cage + peptide bonds in 1 call)
      gl.useProgram(this.cylProg);
      gl.uniformMatrix4fv(this.uCyl.view, false, this.viewMat);
      gl.uniformMatrix4fv(this.uCyl.proj, false, this.projMat);
      gl.bindVertexArray(this.cylVao);
      gl.drawElementsInstanced(gl.TRIANGLES, 36, gl.UNSIGNED_SHORT, 0, sB + nB);

      // ─── PASS 2: Half-Resolution SSAO ───
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.aoFbo);
      gl.viewport(0, 0, this.aoWidth, this.aoHeight);
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);

      gl.useProgram(this.ssaoProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
      gl.uniform1i(this.uSsao.depthTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.normalTex);
      gl.uniform1i(this.uSsao.normalTex, 1);

      const tanY = Math.tan(this.fovY * 0.5);
      gl.uniformMatrix4fv(this.uSsao.proj, false, this.projMat);
      gl.uniform1f(this.uSsao.near, this.near);
      gl.uniform1f(this.uSsao.far, this.far);
      gl.uniform2f(this.uSsao.tanHalfFov, tanY * aspect, tanY);

      gl.bindVertexArray(this.emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // ─── PASS 3: Composite (Bilateral SSAO + Illustrative Ink Outlines + Lighting) ───
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, this.width, this.height);

      gl.useProgram(this.compProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
      gl.uniform1i(this.uComp.colorTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.normalTex);
      gl.uniform1i(this.uComp.normalTex, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
      gl.uniform1i(this.uComp.depthTex, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, this.ssaoTex);
      gl.uniform1i(this.uComp.ssaoTex, 3);

      gl.uniform2f(this.uComp.invRes, 1.0 / this.width, 1.0 / this.height);
      gl.uniform2f(this.uComp.invAoRes, 1.0 / this.aoWidth, 1.0 / this.aoHeight);
      gl.uniform1f(this.uComp.near, this.near);
      gl.uniform1f(this.uComp.far, this.far);

      gl.bindVertexArray(this.emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    }
  }

  const exported = { MolRenderer, CHAIN_PALETTE };
  if (typeof module !== "undefined" && module.exports) {
    module.exports = exported;
  } else {
    globalScope.MolRendererModule = exported;
  }
})(typeof window !== "undefined" ? window : globalThis);
