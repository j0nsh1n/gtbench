// A system under test for gtbench (docs/SPEC.md section 9): bilinear upscaling in a Direct3D 11 compute
// shader, with the card's own time for every frame. It gives the picture of builtin:bilinear up to rounding.
// Positions are 32-bit floats: the error grows with the size, to about 2e-4 input pixels at a width of 3840.
// Build in an "x64 Native Tools" prompt of Visual Studio:
//   cl /nologo /std:c++17 /O2 /EHsc /W4 /utf-8 bilinear.cpp d3d11.lib dxgi.lib d3dcompiler.lib
// Use: bilinear.exe (--warp | --adapter TEXT) [--passes N] --job JOB.json
#define NOMINMAX
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi.h>
#include <wrl/client.h>

#include <charconv>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

static const char SHADER[] = R"(
cbuffer Frame : register(b0) { uint2 in_size; uint2 out_size; uint channels; float2 jitter; uint pad; };
StructuredBuffer<float> src : register(t0);
RWStructuredBuffer<float> dst : register(u0);

// The two inputs around output i on one axis, and the weight of the second.
void taps(uint i, uint n, uint m, float shift, out uint a, out uint b, out float t) {
    float x = (float(i) + 0.5f) * float(n) / float(m) - shift - 0.5f;
    float j = floor(x);
    t = x - j;
    a = uint(clamp(int(j), 0, int(n) - 1));
    b = uint(clamp(int(j) + 1, 0, int(n) - 1));
}

float at(uint x, uint y, uint c) { return src[(y * in_size.x + x) * channels + c]; }

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= out_size.x || id.y >= out_size.y) return;
    uint x0, x1, y0, y1;
    float tx, ty;
    taps(id.x, in_size.x, out_size.x, jitter.x, x0, x1, tx);
    taps(id.y, in_size.y, out_size.y, jitter.y, y0, y1, ty);
    for (uint c = 0; c < channels; ++c) {
        float top = at(x0, y0, c) * (1.0f - tx) + at(x1, y0, c) * tx;
        float bottom = at(x0, y1, c) * (1.0f - tx) + at(x1, y1, c) * tx;
        dst[(id.y * out_size.x + id.x) * channels + c] = top * (1.0f - ty) + bottom * ty;
    }
}
)";

struct Params { UINT in[2], out[2], channels; float jitter[2]; UINT pad; };

// ---- Errors: one line on standard error, exit code 1.

static ID3D11Device* g_device = nullptr;

[[noreturn]] static void fail(std::string what) {
    for (char& c : what)
        if (c == '\n' || c == '\r') c = ' ';
    throw std::runtime_error(what);
}

static void check(HRESULT hr, const char* call) {
    if (SUCCEEDED(hr)) return;
    char text[160];
    std::snprintf(text, sizeof text, "%s failed: HRESULT 0x%08lX", call, static_cast<unsigned long>(hr));
    std::string line = text;
    if (hr == DXGI_ERROR_DEVICE_REMOVED && g_device) {
        std::snprintf(text, sizeof text, "; GetDeviceRemovedReason 0x%08lX",
                      static_cast<unsigned long>(g_device->GetDeviceRemovedReason()));
        line += text;
    }
    fail(line);
}

static std::string utf8(const wchar_t* wide) {
    int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return "";
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), n, nullptr, nullptr);
    out.pop_back();
    return out;
}

// ---- Files.

static std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) fail("cannot open " + utf8(path.c_str()));
    std::string bytes(static_cast<size_t>(in.tellg()), '\0');
    in.seekg(0);
    if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size())))
        fail("cannot read " + utf8(path.c_str()));
    return bytes;
}

static void write_file(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) fail("cannot write " + utf8(path.c_str()));
}

// ---- JSON: objects, arrays, strings, numbers and null; anything else stops the program.

struct Json {
    char kind = 'n';  // '"' string, '#' number, '[' array, '{' object, 'n' null
    double number = 0;
    std::string text;
    std::vector<Json> items;
    std::map<std::string, Json> fields;

    const Json& as(char wanted) const {
        if (kind != wanted) fail("job file: a value has the wrong type");
        return *this;
    }
    const Json& get(const char* key, char wanted) const {
        auto found = as('{').fields.find(key);
        if (found == fields.end()) fail(std::string("job file: no field \"") + key + "\"");
        return found->second.as(wanted);
    }
};

struct Reader {
    const std::string& s;
    size_t at = 0;

    [[noreturn]] void bad(const char* what) { fail("job file: " + std::string(what) + " at byte " + std::to_string(at)); }
    char peek() {
        while (at < s.size() && (s[at] == ' ' || s[at] == '\t' || s[at] == '\n' || s[at] == '\r')) ++at;
        return at < s.size() ? s[at] : '\0';
    }
    bool take(char c) {
        if (peek() != c) return false;
        ++at;
        return true;
    }
    unsigned hex4() {
        unsigned v = 0;
        if (at + 4 > s.size() || std::from_chars(s.data() + at, s.data() + at + 4, v, 16).ptr != s.data() + at + 4)
            bad("a bad \\u escape");
        at += 4;
        return v;
    }
    std::string string() {
        if (!take('"')) bad("a string was expected");
        std::string out;
        while (true) {
            if (at >= s.size()) bad("a string does not end");
            char c = s[at++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) bad("a control character in a string");
            if (c != '\\') { out += c; continue; }
            char e = at < s.size() ? s[at++] : '\0';
            const char* plain = "\"\\/bfnrt";
            const char* found = e ? std::strchr(plain, e) : nullptr;
            if (found) { out += "\"\\/\b\f\n\r\t"[found - plain]; continue; }
            if (e != 'u') bad("an unknown escape");
            wchar_t units[3] = {static_cast<wchar_t>(hex4())};
            if (units[0] >= 0xD800 && units[0] < 0xDC00) {  // the first half of a pair
                if (s.compare(at, 2, "\\u") != 0) bad("half a surrogate pair");
                at += 2;
                units[1] = static_cast<wchar_t>(hex4());
            }
            const std::string letter = utf8(units);
            if (letter.empty()) bad("a \\u escape that is no character");
            out += letter;
        }
    }
    Json value(int depth = 0) {
        if (depth > 16) bad("nesting too deep");
        static const std::regex number("-?(0|[1-9][0-9]*)([.][0-9]+)?([eE][+-]?[0-9]+)?");
        Json v;
        const char c = peek();
        std::cmatch found;
        if (c == '"') {
            v.kind = c;
            v.text = string();
        } else if (take('[')) {
            v.kind = c;
            if (take(']')) return v;
            do v.items.push_back(value(depth + 1));
            while (take(','));
            if (!take(']')) bad("']' was expected");
        } else if (take('{')) {
            v.kind = c;
            if (take('}')) return v;
            do {
                std::string key = string();
                if (!take(':')) bad("':' was expected");
                if (!v.fields.emplace(key, value(depth + 1)).second) bad("a field twice");
            } while (take(','));
            if (!take('}')) bad("'}' was expected");
        } else if (s.compare(at, 4, "null") == 0) {
            at += 4;
        } else if (std::regex_search(s.data() + at, s.data() + s.size(), found, number,
                                     std::regex_constants::match_continuous)) {
            v.kind = '#';
            if (std::from_chars(found[0].first, found[0].second, v.number).ec != std::errc()) bad("a number out of range");
            at += found.length();
        } else {
            bad("a value this reader does not know");
        }
        return v;
    }
};

static std::string json_string(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (static_cast<unsigned char>(c) < 0x20) c = ' ';
        out += c;
    }
    return out + "\"";
}

static UINT whole(const Json& v, double low, double high, const char* name) {
    double n = v.as('#').number;
    if (!(n >= low && n <= high) || n != static_cast<double>(static_cast<UINT>(n)))
        fail(std::string("job file: ") + name + " is out of range");
    return static_cast<UINT>(n);
}

// ---- .npy: <f4, C order, (height, width, 1 or 3).

static std::vector<float> read_npy(const fs::path& path, const UINT size[2], UINT& channels) {
    const std::string bytes = read_file(path);
    const std::string name = utf8(path.c_str()) + ": ";
    if (bytes.size() < 10 || bytes.compare(0, 8, "\x93NUMPY\x01\x00", 8) != 0) fail(name + "not a .npy file of version 1");
    size_t header_len = static_cast<unsigned char>(bytes[8]) + 256u * static_cast<unsigned char>(bytes[9]);
    if (10 + header_len > bytes.size()) fail(name + "the header is cut short");
    const std::string header = bytes.substr(10, header_len);
    if (header.find("'descr': '<f4'") == std::string::npos) fail(name + "the samples are not <f4");
    if (header.find("'fortran_order': False") == std::string::npos) fail(name + "not in C order");
    size_t open = header.find("'shape': (");
    unsigned h = 0, w = 0, c = 0;
    int used = 0;
    if (open == std::string::npos ||
        sscanf_s(header.c_str() + open, "'shape': (%u, %u, %u)%n", &h, &w, &c, &used) != 3 || used == 0)
        fail(name + "the shape is not (height, width, channels)");
    if (w != size[0] || h != size[1]) fail(name + "the size is not the job's in_size");
    if (c != 1 && c != 3) fail(name + "the channels are not 1 or 3");
    channels = c;
    std::vector<float> data(static_cast<size_t>(w) * h * c);
    if (bytes.size() - 10 - header_len != data.size() * 4) fail(name + "the data does not fit the shape");
    std::memcpy(data.data(), bytes.data() + 10 + header_len, data.size() * 4);
    return data;
}

static std::string npy(const std::vector<float>& data, const UINT size[2], UINT channels) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(size[1]) + ", " +
                         std::to_string(size[0]) + ", " + std::to_string(channels) + "), }";
    header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
    header += '\n';
    std::string out("\x93NUMPY\x01\x00", 8);
    out += static_cast<char>(header.size() & 0xFF);
    out += static_cast<char>(header.size() >> 8);
    out += header;
    out.append(reinterpret_cast<const char*>(data.data()), data.size() * 4);
    return out;
}

// ---- The card.

struct Card {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    ComPtr<ID3D11ComputeShader> shader;
    ComPtr<ID3D11Buffer> params, input, output, staging;
    ComPtr<ID3D11ShaderResourceView> input_view;
    ComPtr<ID3D11UnorderedAccessView> output_view;
    ComPtr<ID3D11Query> disjoint, start, stop;
    std::string name, driver;
    UINT channels = 0;

    // A null text means WARP, which runs on the processor.
    void open(const std::string* text) {
        ComPtr<IDXGIAdapter1> chosen;
        if (text) {
            ComPtr<IDXGIFactory1> factory;
            check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
            std::string all, first;
            bool several = false;
            for (UINT i = 0;; ++i) {
                ComPtr<IDXGIAdapter1> adapter;
                HRESULT hr = factory->EnumAdapters1(i, &adapter);
                if (hr == DXGI_ERROR_NOT_FOUND) break;
                check(hr, "EnumAdapters1");
                DXGI_ADAPTER_DESC1 desc;
                check(adapter->GetDesc1(&desc), "GetDesc1");
                std::string found = utf8(desc.Description);
                all += (all.empty() ? "" : ", ") + json_string(found);
                if (found.find(*text) == std::string::npos) continue;
                if (!chosen) { chosen = adapter; first = found; }
                else if (found != first) several = true;
            }
            if (!chosen || several)
                fail(std::string(several ? "several adapters contain " : "no adapter contains ") + json_string(*text) +
                     "; there are " + all);
        }
        const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
        check(D3D11CreateDevice(chosen.Get(), text ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_WARP, nullptr, 0, &level,
                                1, D3D11_SDK_VERSION, &device, nullptr, &context),
              "D3D11CreateDevice");
        g_device = device.Get();

        ComPtr<IDXGIDevice> dxgi;
        check(device.As(&dxgi), "QueryInterface(IDXGIDevice)");
        ComPtr<IDXGIAdapter> adapter;
        check(dxgi->GetAdapter(&adapter), "GetAdapter");
        DXGI_ADAPTER_DESC desc;
        check(adapter->GetDesc(&desc), "GetDesc");
        name = utf8(desc.Description);
        LARGE_INTEGER v;
        check(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &v), "CheckInterfaceSupport");
        driver = std::to_string(HIWORD(v.HighPart)) + "." + std::to_string(LOWORD(v.HighPart)) + "." +
                 std::to_string(HIWORD(v.LowPart)) + "." + std::to_string(LOWORD(v.LowPart));

        ComPtr<ID3DBlob> code, errors;
        HRESULT hr = D3DCompile(SHADER, sizeof SHADER - 1, "bilinear", nullptr, nullptr, "main", "cs_5_0",
                                D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_WARNINGS_ARE_ERRORS, 0, &code, &errors);
        if (FAILED(hr) && errors) fail(std::string("D3DCompile: ") + static_cast<const char*>(errors->GetBufferPointer()));
        check(hr, "D3DCompile");
        check(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &shader),
              "CreateComputeShader");
        const D3D11_BUFFER_DESC constants = {sizeof(Params), D3D11_USAGE_DEFAULT, D3D11_BIND_CONSTANT_BUFFER, 0, 0, 0};
        check(device->CreateBuffer(&constants, nullptr, &params), "CreateBuffer(constants)");
        D3D11_QUERY_DESC query = {D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
        check(device->CreateQuery(&query, &disjoint), "CreateQuery(disjoint)");
        query.Query = D3D11_QUERY_TIMESTAMP;
        check(device->CreateQuery(&query, &start), "CreateQuery(start)");
        check(device->CreateQuery(&query, &stop), "CreateQuery(stop)");
    }

    void buffers(size_t in_count, size_t out_count) {
        D3D11_BUFFER_DESC d = {static_cast<UINT>(in_count * 4), D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0,
                               D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 4};
        check(device->CreateBuffer(&d, nullptr, input.ReleaseAndGetAddressOf()), "CreateBuffer(input)");
        d.ByteWidth = static_cast<UINT>(out_count * 4);
        d.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        check(device->CreateBuffer(&d, nullptr, output.ReleaseAndGetAddressOf()), "CreateBuffer(output)");
        d = {d.ByteWidth, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0, 0};
        check(device->CreateBuffer(&d, nullptr, staging.ReleaseAndGetAddressOf()), "CreateBuffer(staging)");
        check(device->CreateShaderResourceView(input.Get(), nullptr, input_view.ReleaseAndGetAddressOf()),
              "CreateShaderResourceView");
        check(device->CreateUnorderedAccessView(output.Get(), nullptr, output_view.ReleaseAndGetAddressOf()),
              "CreateUnorderedAccessView");
    }

    template <class T>
    T wait(ID3D11Query* query) {
        T data{};
        HRESULT hr;
        while ((hr = context->GetData(query, &data, sizeof data, 0)) == S_FALSE) Sleep(1);
        check(hr, "GetData");
        return data;
    }

    // One frame: the milliseconds the card needed for the passes, and the picture in `out`.
    double frame(const Params& p, const std::vector<float>& in, std::vector<float>& out, int passes) {
        if (p.channels != channels) {
            buffers(in.size(), out.size());
            channels = p.channels;
        }
        context->UpdateSubresource(params.Get(), 0, nullptr, &p, 0, 0);
        context->UpdateSubresource(input.Get(), 0, nullptr, in.data(), 0, 0);
        context->CSSetShader(shader.Get(), nullptr, 0);
        context->CSSetConstantBuffers(0, 1, params.GetAddressOf());
        context->CSSetShaderResources(0, 1, input_view.GetAddressOf());
        context->CSSetUnorderedAccessViews(0, 1, output_view.GetAddressOf(), nullptr);
        double ms = -1;
        for (int attempt = 0; ms < 0; ++attempt) {
            if (attempt > 10) fail("the timestamps were disjoint in every attempt at a frame");
            context->Begin(disjoint.Get());
            context->End(start.Get());
            for (int i = 0; i < passes; ++i) context->Dispatch((p.out[0] + 7) / 8, (p.out[1] + 7) / 8, 1);
            context->End(stop.Get());
            context->End(disjoint.Get());
            context->Flush();
            auto clock = wait<D3D11_QUERY_DATA_TIMESTAMP_DISJOINT>(disjoint.Get());
            UINT64 first = wait<UINT64>(start.Get()), last = wait<UINT64>(stop.Get());
            if (!clock.Disjoint && clock.Frequency != 0)
                ms = static_cast<double>(last - first) * 1000.0 / static_cast<double>(clock.Frequency);
        }
        context->CopyResource(staging.Get(), output.Get());
        D3D11_MAPPED_SUBRESOURCE mapped;
        check(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped), "Map");
        std::memcpy(out.data(), mapped.pData, out.size() * 4);
        context->Unmap(staging.Get(), 0);
        return ms;
    }
};

static void run(int argc, wchar_t** argv) {
    bool warp = false;
    std::string adapter;
    int passes = 1;
    fs::path job_file;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = utf8(argv[i]);
        if (flag == "--warp") { warp = true; continue; }
        if (i + 1 >= argc) fail("unknown argument or missing value: " + flag);
        const std::string value = utf8(argv[++i]);
        if (flag == "--adapter" && !value.empty()) adapter = value;
        else if (flag == "--job") job_file = argv[i];
        else if (flag == "--passes") {
            const char* end = value.data() + value.size();
            auto parsed = std::from_chars(value.data(), end, passes);
            if (parsed.ec != std::errc() || parsed.ptr != end || passes < 1 || passes > 1000)
                fail("--passes is a whole number from 1 to 1000");
        } else fail("unknown argument or empty value: " + flag);
    }
    // No card is used by accident: one of the two must be named.
    if (warp == !adapter.empty()) fail("give --warp or --adapter TEXT, one of the two");
    if (job_file.empty()) fail("--job JOB.json is missing");

    const std::string text = read_file(job_file);
    Reader reader{text};
    const Json job = reader.value();
    if (reader.peek() != '\0' || reader.at != text.size()) reader.bad("text after the value");
    if (job.get("schema", '"').text != "gtbench.job/1") fail("job file: the schema is not gtbench.job/1");
    const std::vector<Json>& in_size = job.get("in_size", '[').items;
    const std::vector<Json>& out_size = job.get("out_size", '[').items;
    if (in_size.size() != 2 || out_size.size() != 2) fail("job file: a size is not [width, height]");
    Params p = {};
    for (int a = 0; a < 2; ++a) {
        p.in[a] = whole(in_size[a], 1, 16384, "in_size");
        p.out[a] = whole(out_size[a], 1, 16384, "out_size");
    }
    const std::string transfer = job.get("transfer", '"').text;
    const fs::path out_dir = fs::u8path(job.get("out_dir", '"').text);
    const std::vector<Json>& frames = job.get("frames", '[').items;

    Card card;
    card.open(warp ? nullptr : &adapter);
    std::error_code made;
    fs::create_directories(out_dir, made);
    if (made) fail("cannot make the folder " + utf8(out_dir.c_str()));

    std::string times;
    for (const Json& frame : frames) {
        const UINT index = whole(frame.get("index", '#'), 0, 4294967295.0, "index");
        const std::vector<Json>& jitter = frame.get("jitter", '[').items;
        if (jitter.size() != 2) fail("job file: jitter is not [x, y]");
        for (int a = 0; a < 2; ++a) p.jitter[a] = static_cast<float>(jitter[a].as('#').number);
        const std::vector<float> in = read_npy(fs::u8path(frame.get("input", '"').text), p.in, p.channels);
        // A buffer of Direct3D 11 is at most 2 GiB.
        const unsigned long long count = 1ull * p.out[0] * p.out[1] * p.channels;
        if (count > (1ull << 29)) fail("out_size is too large for one buffer");
        std::vector<float> out(static_cast<size_t>(count));
        const double ms = card.frame(p, in, out, passes);
        char name[32], number[40];
        std::snprintf(name, sizeof name, "%04u.npy", index);
        write_file(out_dir / name, npy(out, p.out, p.channels));
        std::snprintf(number, sizeof number, "%.9g", ms);
        times += (times.empty() ? "" : ", ") + std::string(number);
    }
    const std::string notes = "adapter: " + card.name + "; driver " + card.driver + "; passes " +
                              std::to_string(passes) + "; frame_ms: the compute passes on the card's clock";
    write_file(out_dir / "result.json", "{\n  \"schema\": \"gtbench.result/1\",\n  \"transfer\": " + json_string(transfer) +
                                            ",\n  \"frame_ms\": [" + times + "],\n  \"notes\": " + json_string(notes) + "\n}\n");
}

int wmain(int argc, wchar_t** argv) {
    try {
        run(argc, argv);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "bilinear: %s\n", e.what());
        return 1;
    }
}
