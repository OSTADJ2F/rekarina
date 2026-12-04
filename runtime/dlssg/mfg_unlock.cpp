// DLSS Multi Frame Generation on RTX 40 (Ada): see mfg_unlock.h.
//
// SPDX-License-Identifier: MIT (the parts ported from the two projects below; the file is part of rekarina_dlssg.dll)
//
// Ported from two MIT-licensed projects (THIRD_PARTY_NOTICES.md):
//   - MFG Unlocker by Michael Robles (dashdogy, https://github.com/dashdogy/MFG-Unlocker): the provider's multi-frame
//     count/index gate (source/native/ngx_mfg_gate.h) and the plugin's frame-count clamp
//     (source/native/universal_wrapper_profile.h, patcher.cpp PatchUniqueWrapperMaximumPattern), and the diagnosis and
//     technique of the midpoint fix. Copyright (c) 2026 Michael Robles.
//   - MFGAdaUnlock-RenoDx by ImDreamt (https://github.com/mavismmg/MFGAdaUnlock-RenoDx): the midpoint fix as written
//     there (src/addons/mfgunlock/midpoint.hpp: the LZ4 block decoder, the fatbin walk, the PTX rewrite and the
//     descriptor redirect). Copyright (c) 2026 ImDreamt.
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
//   documentation files (the "Software"), to deal in the Software without restriction, including without limitation
//   the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
//   permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of
//   the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//   THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//   TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// What is patched, all in this process's memory as each image is mapped, and only where the exact shape is found once
// (anything else is left alone and logged, and the game then offers 2X only):
//
//   1. The DLSS-G provider (nvngx_dlssg.dll, or the copy NGX takes from the driver's store,
//      C:\ProgramData\NVIDIA\NGX\models\dlssg\versions\<n>\files\*.bin): its count/index validator turns a request for
//      more than one generated frame down on a GPU older than Blackwell:
//          84 D2                test dl, dl
//          0F 84 rel32          je   <the one-frame path, which starts with cmp r8d, 1>
//          BE 05 00 00 00       mov  esi, 5
//      The je becomes EB 04 (jmp over the rest of its displacement), so the multi-frame path runs.
//   2. The same provider's interpolation kernel (the sm_89 PTX of Kernel_EstimateIntermMvecsScatter) blends the two
//      real frames with a compiled-in 0.5, so on Ada 4X showed three copies of the midpoint frame. Its PTX is rebuilt
//      with the blend weight read from the kernel's own temporal parameter and the descriptors that name the kernel
//      are pointed at the rebuilt fatbin (which ends after that PTX, so the driver compiles it instead of loading the
//      precompiled sm_89 code).
//   3. Streamline's DLSS-G plugin (sl.dlss_g.dll, or its override from NVIDIA's store) lowers its own maximum to the
//      provider's device value, 1 on Ada:
//          BA imm32             mov   edx, <compiled maximum: 1, 3 or 5>
//          3B CA                cmp   ecx, edx
//          0F 42 D1             cmovb edx, ecx
//      The cmovb becomes three nops, so the plugin keeps its compiled maximum (5 generated frames, 6X, in 2.14).
//   4. With software pacing (arm's soft_pacing, REKARINA_DLSSG_ADA_SOFT_PACING), the same plugin's choice of pacer:
//      one byte of its DLSS-G context, 0 when the provider's frame generation model is version 2 or later and 1 when
//      it finds an older one ("FG1 DLL has been detected: forcing flip-metering off"). At 0, once the driver has
//      accepted VK_NV_present_metering for 30 frames, the plugin presents a real frame and its generated ones as soon
//      as each is ready and leaves their spacing to the display's flip metering. At 1 it waits before each present
//      until that frame's share of the real frame's interval; it still passes the metering request. RTX 50 cards
//      meter flips in their display engine. The RTX 40 driver offers the extension and reports it accepted, yet
//      PresentMon showed the frames reach the screen as they come: at 2X 8.4 and 2.4 ms apart, at 4X 9.5, 0.8, 2.0
//      and 2.3 ms, at 6X 11.4, 1.1, 1.3, 2.2, 4.3 and 5.6 ms, under either Vulkan present method of the NVIDIA
//      control panel. The software pacer spaced them evenly at every multiplier (2X to 6X). The write that keeps 0,
//          81 FA 00 02 00 00    cmp  edx, 0x200        ; the model version
//          0F 8C rel32          jl   <the FG1 check>
//          40 88 /7 disp32      mov  byte [reg+disp], dil   ; 0: flip metering
//      becomes mov byte [reg+disp], 1 (C6 /0 disp32 01, the same 7 bytes), the value the FG1 path itself writes there
//      (found in the same plugin, which confirms the byte's meaning in this build).
//
// Verified offline against the files the game ships (DLSS-G 310.9.16, Streamline 2.14.16) and the driver's store copy
// of the provider: each pattern occurs once, the kernel's PTX is 99626 bytes with 104 midpoint multiplies and one join
// label, and eight descriptors name it.
#include <windows.h>
#include <psapi.h>

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#include <string>
#include <vector>

#include "mfg_unlock.h"

namespace mfg {
namespace {

Nx2SlLog g_log;
SRWLOCK g_lock = SRWLOCK_INIT;
void *g_cookie;
bool g_armed;

// What was found and patched. A provider counts as ready when both its gate and its kernel are patched. NGX maps every
// provider it finds (the driver's own copy in its DriverStore folder, NVIDIA's download, the one beside the game),
// compares their file versions and generates with the newest; an older one stays loaded a moment or is unloaded, and
// the driver's copy can be an older release without the gate (310.2.1 beside 310.9.16). So the game takes more than
// one generated frame when every provider of the newest version still loaded is ready and a plugin's clamp is gone.
struct Image {
    HMODULE base;
    bool provider, gate, midpoint, tried_late;
    uint64_t version;   // the file version (VS_FIXEDFILEINFO: major.minor.build.revision, 16 bits each); 0 unknown
};
Image g_images[16];
unsigned g_count;
int g_plugin_max;   // the plugin's compiled maximum once its clamp is patched (0: none patched)
bool g_plugin_failed;

void say(const char *fmt, ...) {
    if (!g_log) return;
    char s[512];
    va_list a;
    va_start(a, fmt);
    vsnprintf(s, sizeof s, fmt, a);
    va_end(a);
    g_log(s);
}

// ---- the image

const IMAGE_NT_HEADERS64 *headers(const uint8_t *base) {
    const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE || dos->e_lfanew <= 0 || dos->e_lfanew > 0x100000) return nullptr;
    const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS64 *>(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
        nt->FileHeader.NumberOfSections > 96)
        return nullptr;
    return nt;
}

// Calls f(begin, size) for each section with (exec) or without the execute flag, bounded by the image.
template <class F> void each_section(const uint8_t *base, bool exec, F f) {
    const IMAGE_NT_HEADERS64 *nt = headers(base);
    if (!nt) return;
    const size_t image = nt->OptionalHeader.SizeOfImage;
    const IMAGE_SECTION_HEADER *s = IMAGE_FIRST_SECTION(nt);
    for (unsigned i = 0; i < nt->FileHeader.NumberOfSections; i++, s++) {
        const bool x = (s->Characteristics & IMAGE_SCN_MEM_EXECUTE) != 0;
        if (x != exec || !(s->Characteristics & IMAGE_SCN_MEM_READ) || s->VirtualAddress >= image) continue;
        size_t size = s->Misc.VirtualSize;
        if (size > image - s->VirtualAddress) size = image - s->VirtualAddress;
        f(const_cast<uint8_t *>(base) + s->VirtualAddress, size);
    }
}

bool write(void *at, const void *bytes, size_t n, bool code) {
    DWORD old = 0;
    if (!VirtualProtect(at, n, code ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE, &old)) return false;
    memcpy(at, bytes, n);
    if (code) FlushInstructionCache(GetCurrentProcess(), at, n);
    DWORD ignored = 0;
    VirtualProtect(at, n, old, &ignored);
    return true;
}

// ---- 1. the provider's count/index gate (dashdogy, ngx_mfg_gate.h)

const uint8_t kGate[] = {0x84, 0xd2, 0x0f, 0x84, 0, 0, 0, 0, 0xbe, 0x05, 0x00, 0x00, 0x00};
const uint8_t kGateJe[] = {0x0f, 0x84}, kGateJmp[] = {0xeb, 0x04};
const uint8_t kCountOne[] = {0x41, 0x83, 0xf8, 0x01};   // cmp r8d, 1: where the je goes

bool gate_matches(const uint8_t *p) {
    return !memcmp(p, kGate, 2) && (!memcmp(p + 2, kGateJe, 2) || !memcmp(p + 2, kGateJmp, 2)) &&
           !memcmp(p + 8, kGate + 8, 5);
}

bool patch_gate(const uint8_t *base, const wchar_t *path) {
    uint8_t *site = nullptr;
    unsigned found = 0;
    bool bad_target = false;
    each_section(base, true, [&](uint8_t *code, size_t size) {
        for (size_t i = 0; i + sizeof kGate <= size; i++) {
            if (!gate_matches(code + i)) continue;
            found++;
            int32_t disp;
            memcpy(&disp, code + i + 4, 4);
            // the branch goes forward within the section, to the one-frame path
            if (!memcmp(code + i + 2, kGateJe, 2) &&
                (disp <= 0 || disp > 0x1000 || i + 8 + (size_t)disp + sizeof kCountOne > size ||
                 memcmp(code + i + 8 + disp, kCountOne, sizeof kCountOne)))
                bad_target = true;
            site = code + i;
        }
    });
    if (found != 1 || bad_target) {
        say("dlssg: mfg: the provider's multi-frame gate was not found once (%u%s): %ls", found,
            bad_target ? ", unexpected branch" : "", path);
        return false;
    }
    if (!memcmp(site + 2, kGateJmp, 2)) return true;   // already open (another tool)
    if (!write(site + 2, kGateJmp, 2, true)) return say("dlssg: mfg: VirtualProtect failed (%lu)", GetLastError()), false;
    say("dlssg: mfg: provider multi-frame gate opened at RVA 0x%zx: %ls", (size_t)(site + 2 - base), path);
    return true;
}

// ---- 3. the plugin's frame-count clamp (dashdogy, universal_wrapper_profile.h)

bool clamp_matches(const uint8_t *p, uint32_t *max) {
    if (p[0] != 0xBA || p[5] != 0x3B || p[6] != 0xCA) return false;
    memcpy(max, p + 1, 4);
    if (*max != 1 && *max != 3 && *max != 5) return false;
    return (p[7] == 0x0F && p[8] == 0x42 && p[9] == 0xD1) || (p[7] == 0x90 && p[8] == 0x90 && p[9] == 0x90);
}

bool patch_clamp(const uint8_t *base, const wchar_t *path) {
    uint8_t *site = nullptr;
    unsigned found = 0;
    uint32_t max = 0;
    each_section(base, true, [&](uint8_t *code, size_t size) {
        uint32_t m;
        for (size_t i = 0; i + 10 <= size; i++)
            if (clamp_matches(code + i, &m)) found++, site = code + i, max = m;
    });
    if (found != 1) {
        say("dlssg: mfg: the plugin's frame-count clamp was not found once (%u): %ls", found, path);
        return false;
    }
    static const uint8_t nops[] = {0x90, 0x90, 0x90};
    if (memcmp(site + 7, nops, 3) && !write(site + 7, nops, 3, true))
        return say("dlssg: mfg: VirtualProtect failed (%lu)", GetLastError()), false;
    say("dlssg: mfg: plugin keeps its compiled maximum of %u generated frames (%ux) at RVA 0x%zx: %ls", max, max + 1,
        (size_t)(site + 7 - base), path);
    if ((int)max > g_plugin_max) g_plugin_max = (int)max;
    return true;
}

// ---- 4. the plugin's pacer (the FG1 fallback ImDreamt's addon_streamline.inl forces; this match is our own)

bool g_soft_pacing;

// The model-version test and its write of 0 (flip metering), or the same site already rewritten to 1. *disp: the
// context offset; *rm: the base register.
bool pacing_matches(const uint8_t *p, uint32_t *disp, uint8_t *rm, bool *done) {
    static const uint8_t test[] = {0x81, 0xFA, 0x00, 0x02, 0x00, 0x00, 0x0F, 0x8C};
    if (memcmp(p, test, sizeof test)) return false;
    const uint8_t *w = p + 12;
    if (w[0] == 0x40 && w[1] == 0x88 && (w[2] >> 6) == 2 && ((w[2] >> 3) & 7) == 7 && (w[2] & 7) != 4) {
        *rm = w[2] & 7, *done = false;
    } else if (w[0] == 0xC6 && (w[1] >> 6) == 2 && ((w[1] >> 3) & 7) == 0 && (w[1] & 7) != 4 && w[6] == 1) {
        *rm = w[1] & 7, *done = true;
        memcpy(disp, w + 2, 4);
        return true;
    } else {
        return false;
    }
    memcpy(disp, w + 3, 4);
    return true;
}

bool patch_pacing(const uint8_t *base, const wchar_t *path) {
    uint8_t *site = nullptr;
    unsigned found = 0, fallback = 0;
    uint32_t disp = 0;
    uint8_t rm = 0;
    bool done = false;
    each_section(base, true, [&](uint8_t *code, size_t size) {
        uint32_t d;
        uint8_t r;
        bool x;
        for (size_t i = 0; i + 19 <= size; i++)
            if (pacing_matches(code + i, &d, &r, &x)) found++, site = code + i + 12, disp = d, rm = r, done = x;
    });
    if (found != 1) {
        say("dlssg: mfg: the plugin's pacer choice was not found once (%u): flip metering stays: %ls", found, path);
        return false;
    }
    // the FG1 path's own write of 1 to the same byte: mov byte [any+disp], 1
    each_section(base, true, [&](uint8_t *code, size_t size) {
        for (size_t i = 0; i + 7 <= size; i++)
            if (code[i] == 0xC6 && (code[i + 1] >> 6) == 2 && ((code[i + 1] >> 3) & 7) == 0 && (code[i + 1] & 7) != 4 &&
                code[i + 6] == 1 && !memcmp(code + i + 2, &disp, 4) && code + i != site)
                fallback++;
    });
    if (!fallback) {
        say("dlssg: mfg: the plugin's software pacer fallback was not found: flip metering stays: %ls", path);
        return false;
    }
    if (!done) {
        uint8_t mov[7] = {0xC6, (uint8_t)(0x80 | rm), 0, 0, 0, 0, 0x01};
        memcpy(mov + 2, &disp, 4);
        if (!write(site, mov, sizeof mov, true)) return say("dlssg: mfg: VirtualProtect failed (%lu)", GetLastError()), false;
    }
    say("dlssg: mfg: plugin spaces the frames with its software pacer (context byte 0x%x) at RVA 0x%zx: %ls",
        disp, (size_t)(site - base), path);
    return true;
}

// ---- 2. the kernel's midpoint (ImDreamt, midpoint.hpp; technique by dashdogy)

constexpr uint32_t kFatbinMagic = 0xBA55ED50u;
constexpr size_t kOuterHeader = 16;
constexpr uint32_t kPtxKind = 1, kAdaArch = 89;
constexpr uint64_t kUncompressedFlags = 0x41;
constexpr size_t kExpectedMidpoints = 104;
constexpr char kJoinLabel[] = "$L__BB0_3:", kMidpointBits[] = "0f3F000000", kMulPrefix[] = "mul.ftz.f32 ";

// The kernel by the exact size of its sm_89 PTX and the names its descriptors point at. NVIDIA renamed every kernel
// in 310.9; the temporal program is otherwise the same.
struct TemporalProfile {
    size_t ptx_bytes;
    const char *entry_name, *descriptor_name;
    ptrdiff_t entry_name_offset, descriptor_name_offset;
};
const TemporalProfile kProfiles[] = {
    {99362, "main_kernel", "dlfg_kernel", 0x10, 0x28},
    {99626, "Kernel_EstimateIntermMvecsScatter", "EstimateIntermMvecsScatter", 0x10, -0x08},
};

uint16_t u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
uint32_t u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
uint64_t u64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

// LZ4 block format: token high nibble = literal run, low nibble = match length - 4, 16-bit little-endian offset,
// 0xFF continuation bytes.
bool lz4_block(const uint8_t *src, size_t src_size, uint8_t *dst, size_t dst_size) {
    size_t in = 0, out = 0;
    while (in < src_size) {
        const uint8_t token = src[in++];
        size_t literals = token >> 4;
        if (literals == 15) {
            uint8_t ext;
            do {
                if (in >= src_size) return false;
                literals += ext = src[in++];
            } while (ext == 0xFF);
        }
        if (literals > src_size - in || literals > dst_size - out) return false;
        memcpy(dst + out, src + in, literals);
        in += literals, out += literals;
        if (in == src_size) break;
        if (src_size - in < 2) return false;
        const size_t back = (size_t)src[in] | ((size_t)src[in + 1] << 8);
        in += 2;
        if (back == 0 || back > out) return false;
        size_t match = 4 + (token & 0x0F);
        if ((token & 0x0F) == 15) {
            uint8_t ext;
            do {
                if (in >= src_size) return false;
                match += ext = src[in++];
            } while (ext == 0xFF);
        }
        if (match > dst_size - out) return false;
        for (size_t i = 0; i < match; i++) dst[out + i] = dst[out + i - back];
        out += match;
    }
    return in == src_size && out == dst_size;
}

// The sm_89 PTX entry of a fatbin, by walking its entry list.
bool ada_ptx_entry(const uint8_t *fat, size_t fat_size, size_t &entry) {
    if (fat_size < kOuterHeader || u32(fat) != kFatbinMagic || u16(fat + 6) != kOuterHeader) return false;
    if (u64(fat + 8) + kOuterHeader != fat_size) return false;
    for (size_t p = kOuterHeader; p + 64 <= fat_size;) {
        const uint32_t kind = u16(fat + p), hdr = u32(fat + p + 4);
        const uint64_t payload = u64(fat + p + 8);
        if (hdr < 64 || payload == 0 || p + hdr + payload > fat_size) return false;
        if (kind == kPtxKind && u32(fat + p + 28) == kAdaArch) return entry = p, true;
        p += hdr + payload;
    }
    return false;
}

// Decompresses the sm_89 PTX, makes the blend weight the kernel's temporal parameter, and writes a fatbin that ends
// after that entry (stored uncompressed), so the driver compiles the PTX instead of loading the precompiled cubin.
bool rebuild(const uint8_t *fat, size_t fat_size, const TemporalProfile &profile, std::vector<uint8_t> &out,
             std::string &why) {
    size_t entry = 0;
    if (!ada_ptx_entry(fat, fat_size, entry)) return why = "no sm_89 PTX entry", false;
    const uint32_t hdr = u32(fat + entry + 4), compressed = u32(fat + entry + 16);
    const uint64_t raw = u64(fat + entry + 56);
    if (compressed == 0 || raw == 0 || raw > (8u << 20)) return why = "PTX entry is not compressed as expected", false;
    if (raw != profile.ptx_bytes) return why = "PTX size differs", false;
    std::vector<uint8_t> ptx((size_t)raw);
    if (!lz4_block(fat + entry + hdr, compressed, ptx.data(), ptx.size())) return why = "LZ4 decompression failed", false;

    const std::string param = std::string(profile.entry_name) + "_param_0";
    const std::string text(reinterpret_cast<const char *>(ptx.data()), ptx.size());
    if (text.find(std::string(".entry ") + profile.entry_name + "(") == std::string::npos ||
        text.find(".param .align 8 .b8 " + param + "[144]") == std::string::npos ||
        text.find(".reg .f32 %f<1362>;") == std::string::npos)
        return why = "temporal kernel signature changed", false;

    const char *b = text.data();
    const size_t n = text.size(), label_len = sizeof kJoinLabel - 1;
    size_t label = SIZE_MAX;
    for (size_t i = 0; i + label_len <= n; i++) {
        if (memcmp(b + i, kJoinLabel, label_len)) continue;
        if (label != SIZE_MAX) return why = "join label is not unique", false;
        label = i;
    }
    if (label == SIZE_MAX) return why = "join label not found", false;
    size_t insertion = label + label_len;
    while (insertion < n && b[insertion] != '\n') insertion++;
    if (insertion >= n) return why = "join label has no line end", false;
    insertion++;

    // every midpoint constant that ends a mul.ftz.f32 line
    const size_t mid_len = sizeof kMidpointBits - 1, mul_len = sizeof kMulPrefix - 1;
    std::vector<size_t> marks;
    for (size_t i = 0; i + mid_len < n; i++) {
        if (memcmp(b + i, kMidpointBits, mid_len) || b[i + mid_len] != ';') continue;
        size_t line = i;
        while (line > 0 && b[line - 1] != '\n') line--;
        if (i - line < mul_len || memcmp(b + line, kMulPrefix, mul_len)) continue;
        marks.push_back(i);
    }
    if (marks.size() != kExpectedMidpoints) return why = "midpoint multiplies differ in number", false;
    if (marks.front() <= insertion) return why = "first midpoint precedes the injection point", false;

    // t for this generated frame, then 1 - t: the first half of the blends goes current -> previous, the second
    // previous -> current
    const std::string temporal = "ld.param.f32 %f134, [" + param + "+32];\r\n"
                                 "mov.f32 %f135, 0f3F800000;\r\n"
                                 "sub.ftz.f32 %f136, %f135, %f134;\r\n";
    std::string patched;
    patched.reserve(n + temporal.size());
    patched.append(b, insertion);
    patched += temporal;
    size_t src = insertion;
    for (size_t i = 0; i < marks.size(); i++) {
        patched.append(b + src, marks[i] - src);
        patched += i < kExpectedMidpoints / 2 ? "%f136" : "%f134";
        src = marks[i] + mid_len;
    }
    patched.append(b + src, n - src);

    const size_t padded = (patched.size() + 7) & ~size_t{7}, total = entry + hdr + padded;
    out.assign(fat, fat + entry + hdr);
    out.resize(total, 0);
    memcpy(out.data() + entry + hdr, patched.data(), patched.size());
    const uint64_t payload = padded, zero64 = 0, outer = total - kOuterHeader;
    const uint32_t zero32 = 0;
    memcpy(out.data() + entry + 8, &payload, 8);
    memcpy(out.data() + entry + 16, &zero32, 4);
    memcpy(out.data() + entry + 40, &kUncompressedFlags, 8);
    memcpy(out.data() + entry + 56, &zero64, 8);
    memcpy(out.data() + 8, &outer, 8);
    return true;
}

bool points_to(const uint8_t *base, size_t image, uint64_t value, const char *expected) {
    const uintptr_t start = (uintptr_t)base;
    const size_t len = strlen(expected);
    if (value < start || value - start >= image || image - (value - start) < len + 1) return false;   // no wrap
    return !memcmp((const void *)value, expected, len + 1);
}

bool read_near(const uint8_t *base, size_t image, const uint8_t *slot, ptrdiff_t displacement, uint64_t &value) {
    const intptr_t field = (intptr_t)slot + displacement;
    if (field < (intptr_t)base || field + 8 > (intptr_t)(base + image)) return false;
    memcpy(&value, (const void *)field, 8);
    return true;
}

// The fatbin a descriptor points at, when the descriptor names the temporal kernel and the fatbin's sm_89 PTX has the
// profile's size.
const TemporalProfile *temporal_slot(const uint8_t *base, size_t image, const uint8_t *slot, const uint8_t *&fat,
                                     size_t &fat_size) {
    uint64_t value;
    memcpy(&value, slot, 8);
    if (value < (uintptr_t)base || value > (uintptr_t)base + image - kOuterHeader) return nullptr;
    const uint8_t *candidate = (const uint8_t *)value;
    if (u32(candidate) != kFatbinMagic) return nullptr;
    for (const TemporalProfile &p : kProfiles) {
        uint64_t entry_name, desc_name;
        if (!read_near(base, image, slot, p.entry_name_offset, entry_name) ||
            !read_near(base, image, slot, p.descriptor_name_offset, desc_name) ||
            !points_to(base, image, entry_name, p.entry_name) || !points_to(base, image, desc_name, p.descriptor_name))
            continue;
        const uint64_t declared = u64(candidate + 8);
        if (declared > (16u << 20)) return nullptr;
        const size_t total = (size_t)declared + kOuterHeader;
        if (total < 1024 || total > (uintptr_t)base + image - value) return nullptr;
        size_t e;
        if (!ada_ptx_entry(candidate, total, e) || u64(candidate + e + 56) != p.ptx_bytes) return nullptr;
        fat = candidate, fat_size = total;
        return &p;
    }
    return nullptr;
}

// Points every descriptor of the temporal kernel at a rebuilt fatbin. The provider carries several identical
// descriptors in separate tables and which one the runtime picks is not known, so all are redirected. The rebuilt
// fatbin is never freed: the provider may read it as long as the process runs.
bool patch_midpoint(const uint8_t *base, const wchar_t *path, bool late) {
    const IMAGE_NT_HEADERS64 *nt = headers(base);
    if (!nt) return false;
    const size_t image = nt->OptionalHeader.SizeOfImage;
    std::vector<uint64_t *> slots;
    const uint8_t *fat = nullptr;
    size_t fat_size = 0;
    const TemporalProfile *profile = nullptr;
    void *already = nullptr;   // a slot pointing outside the image at a fatbin: this or another run redirected it
    each_section(base, false, [&](uint8_t *data, size_t size) {
        for (size_t off = 0; off + 8 <= size; off += 8) {
            const uint8_t *f;
            size_t fs;
            const TemporalProfile *p = temporal_slot(base, image, data + off, f, fs);
            if (!p) {
                // a redirected descriptor still has the kernel's names beside it
                uint64_t v, en, dn;
                memcpy(&v, data + off, 8);
                const TemporalProfile &q = kProfiles[1];
                if (!already && (v < (uintptr_t)base || v >= (uintptr_t)base + image) &&
                    read_near(base, image, data + off, q.entry_name_offset, en) &&
                    read_near(base, image, data + off, q.descriptor_name_offset, dn) &&
                    points_to(base, image, en, q.entry_name) && points_to(base, image, dn, q.descriptor_name))
                    already = (void *)v;
                continue;
            }
            if (!fat) fat = f, fat_size = fs, profile = p;
            else if (f != fat) continue;   // a second temporal-looking kernel: left alone
            slots.push_back(reinterpret_cast<uint64_t *>(data + off));
        }
    });
    if (!fat && already) return true;
    if (!fat || slots.empty() || slots.size() > 32) {
        if (late || !slots.empty())
            say("dlssg: mfg: no supported interpolation-kernel descriptor (%zu found): %ls", slots.size(), path);
        return false;
    }
    std::vector<uint8_t> rebuilt;
    std::string why;
    if (!rebuild(fat, fat_size, *profile, rebuilt, why)) {
        say("dlssg: mfg: the interpolation kernel was not rebuilt (%s): %ls", why.c_str(), path);
        return false;
    }
    void *mem = VirtualAlloc(nullptr, rebuilt.size(), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!mem) return say("dlssg: mfg: allocation failed"), false;
    memcpy(mem, rebuilt.data(), rebuilt.size());
    const uint64_t to = (uint64_t)(uintptr_t)mem;
    for (uint64_t *slot : slots)
        if (!write(slot, &to, 8, false)) {
            say("dlssg: mfg: a descriptor could not be written (%lu): %ls", GetLastError(), path);
            return false;   // some may point at the rebuild: it stays allocated
        }
    say("dlssg: mfg: interpolation kernel %s takes each generated frame's time: %zu descriptor(s) moved from a "
        "%zu-byte fatbin to a %zu-byte rebuild: %ls", profile->descriptor_name, slots.size(), fat_size, rebuilt.size(), path);
    return true;
}

// ---- the loader's notifications

void lower(const wchar_t *in, size_t n, wchar_t *out, size_t cap) {
    size_t i = 0;
    for (; i < n && i + 1 < cap; i++) out[i] = (in[i] >= L'A' && in[i] <= L'Z') ? in[i] - L'A' + L'a' : in[i];
    out[i] = 0;
}

// The file version from the image's version resource, 0 without one.
uint64_t file_version(HMODULE base) {
    HRSRC r = FindResourceW(base, MAKEINTRESOURCEW(1), MAKEINTRESOURCEW(16) /* RT_VERSION */);
    HGLOBAL h = r ? LoadResource(base, r) : nullptr;
    const uint8_t *v = h ? static_cast<const uint8_t *>(LockResource(h)) : nullptr;
    const DWORD n = r ? SizeofResource(base, r) : 0;
    for (DWORD o = 0; v && o + 52 <= n; o += 4) {   // VS_FIXEDFILEINFO, 52 bytes, DWORD-aligned, after the key
        uint32_t sig, ms, ls;
        memcpy(&sig, v + o, 4);
        if (sig != 0xFEEF04BDu) continue;
        memcpy(&ms, v + o + 8, 4);
        memcpy(&ls, v + o + 12, 4);
        return (uint64_t)ms << 32 | ls;
    }
    return 0;
}

void provider_attempt(Image &img, const wchar_t *path, bool late) {
    const uint8_t *base = (const uint8_t *)img.base;
    if (!img.gate) img.gate = patch_gate(base, path);
    if (!img.midpoint) img.midpoint = patch_midpoint(base, path, late);
}

void seen(HMODULE base, const wchar_t *path, size_t len) {
    for (unsigned i = 0; i < g_count; i++)
        if (g_images[i].base == base) return;   // the sweep in arm and the notification can both see one module
    wchar_t p[1024];
    lower(path, len, p, sizeof p / sizeof *p);
    const bool provider = wcsstr(p, L"nvngx_dlssg") || wcsstr(p, L"\\models\\dlssg\\");
    const bool plugin = wcsstr(p, L"sl.dlss_g") || wcsstr(p, L"\\sl_dlss_g");
    if (!provider && !plugin) return;
    AcquireSRWLockExclusive(&g_lock);
    if (plugin) {
        if (!patch_clamp((const uint8_t *)base, p)) g_plugin_failed = true;
        if (g_soft_pacing) patch_pacing((const uint8_t *)base, p);   // without it, the driver's metering (no failure)
    } else if (g_count < sizeof g_images / sizeof *g_images) {
        Image &img = g_images[g_count++];
        img = Image{base, true, false, false, false, file_version(base)};
        const uint64_t v = img.version;
        say("dlssg: mfg: provider %u.%u.%u.%u: %ls", (unsigned)(v >> 48), (unsigned)(v >> 32) & 0xffff,
            (unsigned)(v >> 16) & 0xffff, (unsigned)v & 0xffff, p);
        provider_attempt(img, p, false);
    }
    ReleaseSRWLockExclusive(&g_lock);
}

struct UStr {
    USHORT Length, MaximumLength;
    PWSTR Buffer;
};
struct LoadedData {
    ULONG Flags;
    const UStr *FullDllName, *BaseDllName;
    PVOID DllBase;
    ULONG SizeOfImage;
};
constexpr ULONG kReasonLoaded = 1, kReasonUnloaded = 2;
typedef VOID(CALLBACK *Notification)(ULONG reason, const LoadedData *data, PVOID context);
typedef LONG(NTAPI *RegisterFn)(ULONG flags, Notification fn, PVOID context, PVOID *cookie);
typedef LONG(NTAPI *UnregisterFn)(PVOID cookie);

// An unloaded provider is forgotten: NGX dropped it (an older version than another it found), and its memory is no
// longer there to patch or read.
void forget(HMODULE base) {
    AcquireSRWLockExclusive(&g_lock);
    for (unsigned i = 0; i < g_count; i++)
        if (g_images[i].base == base) {
            g_images[i] = g_images[--g_count];
            break;
        }
    ReleaseSRWLockExclusive(&g_lock);
}

VOID CALLBACK on_load(ULONG reason, const LoadedData *data, PVOID) {
    if (reason == kReasonUnloaded && data) return forget((HMODULE)data->DllBase);
    if (reason != kReasonLoaded || !data || !data->FullDllName || !data->FullDllName->Buffer) return;
    seen((HMODULE)data->DllBase, data->FullDllName->Buffer, data->FullDllName->Length / sizeof(wchar_t));
}

}  // namespace

// NVIDIA's PCI device ids rise with each generation. Ada's run from 0x2680 (AD102: 0x2684 RTX 4090) through AD103
// (0x2702..), AD104 (0x2782..), AD106 (0x2803..) and AD107 (0x2882.., laptop and workstation parts up to 0x28F8);
// Blackwell's start at 0x2900 (GB100) and take in every RTX 50 part (GB202 0x2B85 RTX 5090, GB203 0x2C02, GB206
// 0x2D04, GB207 0x2D83, GB205 0x2F04), so every id from 0x2900 is Blackwell or later. Hopper (0x2330..) and older
// cards sit below 0x2680.
Gen generation(unsigned vendor, unsigned device) {
    if (vendor != 0x10de) return kOther;
    if (device >= 0x2900) return kNewer;
    return device >= 0x2680 ? kAda : kOther;
}

Machine ada_present(char *name, unsigned size) {
    if (size) *name = 0;
    HMODULE dxgi = LoadLibraryW(L"dxgi.dll");
    if (!dxgi) return kNoAda;
    typedef HRESULT(WINAPI * CreateFactory)(REFIID, void **);
    auto create = reinterpret_cast<CreateFactory>(reinterpret_cast<void *>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    // IDXGIFactory1, without the DXGI headers: the vtable slots used are EnumAdapters1 (12) and, on the adapter,
    // GetDesc1 (10), Release (2)
    static const GUID factory_iid = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
    void *factory = nullptr;
    bool ada = false, newer = false;
    if (create && SUCCEEDED(create(factory_iid, &factory)) && factory) {
        struct Desc1 {
            WCHAR Description[128];
            UINT VendorId, DeviceId, SubSysId, Revision;
            SIZE_T DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
            LUID AdapterLuid;
            UINT Flags;
        };
        typedef HRESULT(STDMETHODCALLTYPE * EnumAdapters1)(void *, UINT, void **);
        typedef HRESULT(STDMETHODCALLTYPE * GetDesc1)(void *, Desc1 *);
        typedef ULONG(STDMETHODCALLTYPE * Release)(void *);
        void **fv = *(void ***)factory;
        for (UINT i = 0;; i++) {
            void *adapter = nullptr;
            if (FAILED(((EnumAdapters1)fv[12])(factory, i, &adapter)) || !adapter) break;
            void **av = *(void ***)adapter;
            Desc1 d;
            memset(&d, 0, sizeof d);
            if (SUCCEEDED(((GetDesc1)av[10])(adapter, &d)) && !(d.Flags & 2 /* software */)) {
                const Gen g = generation(d.VendorId, d.DeviceId);
                // the name logged: the newer card's when there is one (it decides), else the first Ada card's
                if (size && ((g == kNewer && !newer) || (g == kAda && !ada && !newer)))
                    WideCharToMultiByte(CP_UTF8, 0, d.Description, -1, name, (int)size, nullptr, nullptr);
                if (g == kAda) ada = true;
                if (g == kNewer) newer = true;
            }
            ((Release)av[2])(adapter);
        }
        ((Release)fv[2])(factory);
    }
    return newer ? kNewerPresent : ada ? kAdaOnly : kNoAda;
}

int arm(Nx2SlLog log, int soft_pacing) {
    g_log = log;
    g_soft_pacing = soft_pacing != 0;
    if (g_armed) return 1;
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    auto reg = ntdll ? reinterpret_cast<RegisterFn>(reinterpret_cast<void *>(GetProcAddress(ntdll, "LdrRegisterDllNotification")))
                     : nullptr;
    if (!reg || reg(0, on_load, nullptr, &g_cookie) < 0) {
        say("dlssg: mfg: the loader's notifications are not available: 2X only");
        return 0;
    }
    g_armed = true;
    // anything of DLSS-G's mapped before this (Streamline loads it later; this covers a host that loaded it early)
    HMODULE mods[1024];
    DWORD bytes = 0;
    if (K32EnumProcessModules(GetCurrentProcess(), mods, sizeof mods, &bytes)) {
        wchar_t path[MAX_PATH];
        for (DWORD i = 0; i < bytes / sizeof *mods && i < 1024; i++)
            if (GetModuleFileNameW(mods[i], path, MAX_PATH)) observe(mods[i], path);
    }
    return 1;
}

void observe(HMODULE base, const wchar_t *path) { seen(base, path, wcslen(path)); }

void settle(void) {
    if (!g_armed) return;
    AcquireSRWLockExclusive(&g_lock);
    for (unsigned i = 0; i < g_count; i++) {
        Image &img = g_images[i];
        if ((img.gate && img.midpoint) || img.tried_late) continue;
        img.tried_late = true;
        wchar_t path[MAX_PATH];
        if (!GetModuleFileNameW(img.base, path, MAX_PATH)) continue;   // unloaded: nothing left to patch
        provider_attempt(img, path, true);
    }
    ReleaseSRWLockExclusive(&g_lock);
}

int generated_max(void) {
    if (!g_armed) return 1;
    AcquireSRWLockShared(&g_lock);
    uint64_t newest = 0;
    for (unsigned i = 0; i < g_count; i++)
        if (g_images[i].version > newest) newest = g_images[i].version;
    bool ready = g_count > 0 && g_plugin_max > 1 && !g_plugin_failed;
    for (unsigned i = 0; i < g_count && ready; i++)
        if (g_images[i].version == newest) ready = g_images[i].gate && g_images[i].midpoint;
    const int max = ready ? g_plugin_max : 1;
    ReleaseSRWLockShared(&g_lock);
    return max;
}

int armed(void) { return g_armed; }

void disarm(void) {
    if (!g_armed) return;
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    auto unreg = reinterpret_cast<UnregisterFn>(reinterpret_cast<void *>(GetProcAddress(ntdll, "LdrUnregisterDllNotification")));
    if (unreg && g_cookie) unreg(g_cookie);
    g_cookie = nullptr;
    g_armed = false;
}

}  // namespace mfg
