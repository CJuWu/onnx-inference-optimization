#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;
using namespace std;
using Pixel = array<unsigned char,3>;

void check(HRESULT hr) {
    if (FAILED(hr)) throw runtime_error("Windows image decoder failed, HRESULT " + to_string(hr));
}
struct Com {
    Com() { check(CoInitializeEx(nullptr, COINIT_MULTITHREADED)); }
    ~Com() { CoUninitialize(); }
};

// Bilinear antialiasing with the same pixel centers and two-pass rounding as Pillow.
template<class Read>
Pixel sample(int i, int source, int dest, Read read) {
    double scale = double(source)/dest, radius = max(1.,scale);
    double center = (i+.5)*scale;
    int first = max(0,int(center-radius+.5)), last = min(source,int(center+radius+.5));
    auto weight = [&](int j){ return max(0.,1.-abs(j+.5-center)/radius); };
    double sum = 0;
    for(int j=first;j<last;j++) sum += weight(j);
    constexpr int unit = 1<<22;
    int rgb[3] = {unit/2,unit/2,unit/2};
    for(int j=first;j<last;j++) {
        int coeff = int(weight(j)*unit/sum+.5);
        auto p = read(j);
        for(int c=0;c<3;c++) rgb[c] += coeff*p[c];
    }
    Pixel out{};
    for(int c=0;c<3;c++) out[c] = min(255,rgb[c]/unit);
    return out;
}

vector<float> preprocess(const fs::path& path) {
    if(!fs::is_regular_file(path)) throw runtime_error("Image not found: "+path.u8string());
    ComPtr<IWICImagingFactory> factory;
    check(CoCreateInstance(CLSID_WICImagingFactory,nullptr,CLSCTX_INPROC_SERVER,IID_PPV_ARGS(&factory)));
    ComPtr<IWICBitmapDecoder> decoder;
    check(factory->CreateDecoderFromFilename(path.c_str(),nullptr,GENERIC_READ,WICDecodeMetadataCacheOnDemand,&decoder));
    ComPtr<IWICBitmapFrameDecode> frame;
    check(decoder->GetFrame(0,&frame));
    ComPtr<IWICBitmapSource> source;
    check(WICConvertBitmapSource(GUID_WICPixelFormat24bppRGB,frame.Get(),&source));
    UINT w,h;
    check(source->GetSize(&w,&h));
    if(!w || !h || uint64_t(w)*h>100000000 || max(w,h)>65535)
        throw runtime_error("Unsupported image size");
    vector<Pixel> raw(size_t(w)*h);
    check(source->CopyPixels(nullptr,3*w,3*w*h,raw.front().data()));
    int width=w*256/min(w,h), height=h*256/min(w,h);
    int left=int(nearbyint((width-224)*.5)), top=int(nearbyint((height-224)*.5));
    vector<Pixel> rows(h*224);
    for(unsigned y=0;y<h;y++)
        for(int x=0;x<224;x++)
            rows[y*224+x]=sample(x+left,w,width,[&](int j){ return raw[y*w+j]; });
    constexpr float mean[]={.485f,.456f,.406f}, sd[]={.229f,.224f,.225f};
    vector<float> input(3*224*224);
    for(int y=0;y<224;y++)
        for(int x=0;x<224;x++) {
            auto pixel=sample(y+top,h,height,[&](int j){ return rows[j*224+x]; });
            for(int c=0;c<3;c++) input[(c*224+y)*224+x]=(pixel[c]/255.f-mean[c])/sd[c];
        }
    return input;
}

int wmain(int argc, wchar_t** argv) try {
    Com com;
    wchar_t exe[32768];
    if(!GetModuleFileNameW(nullptr,exe,32768)) throw runtime_error("Cannot locate executable");
    auto dir=fs::path(exe).parent_path();
    fs::path image=dir/"test.jpg";
    bool quantized=false, supplied=false;
    int threads=8, runs=1;
    for(int i=1;i<argc;i++) {
        wstring arg=argv[i];
        if(arg==L"--int8") quantized=true;
        else if(arg==L"--help") {
            cout<<"resnet18.exe [image] [--int8] [--threads 1..128] [--runs 1..10000]\n";
            return 0;
        } else if((arg==L"--threads" || arg==L"--runs") && i+1<argc) {
            wstring val=argv[++i];
            if(val.empty() || val.find_first_not_of(L"0123456789")!=wstring::npos)
                throw runtime_error("Expected a positive integer");
            int n=stoi(val);
            if(n<1 || n>(arg==L"--threads"?128:10000)) throw runtime_error("Value out of range");
            (arg==L"--threads"?threads:runs)=n;
        } else if(!supplied && arg.rfind(L"--",0)!=0) { image=arg; supplied=true; }
        else throw runtime_error("Invalid arguments. See --help");
    }
    ifstream file(dir/"labels.txt");
    vector<string> labels;
    for(string line;getline(file,line);) labels.push_back(line);
    if(labels.size()!=1000) throw runtime_error("Expected 1000 ImageNet labels");
    auto data=preprocess(image);
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING,"resnet18");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    auto model=dir/(quantized?"resnet18_int8.onnx":"resnet18.onnx");
    Ort::Session session(env,model.c_str(),options);
    Ort::AllocatorWithDefaultOptions allocator;
    auto in=session.GetInputNameAllocated(0,allocator), out=session.GetOutputNameAllocated(0,allocator);
    const char *input=in.get(), *output=out.get();
    int64_t dims[]={1,3,224,224};
    auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    auto tensor=Ort::Value::CreateTensor<float>(memory,data.data(),data.size(),dims,4);
    auto infer=[&]{return session.Run(Ort::RunOptions{nullptr},&input,&tensor,1,&output,1);};
    for(int i=0;i<(runs>1?10:0);i++) infer();
    vector<Ort::Value> result;
    vector<double> times;
    for(int i=0;i<runs;i++) {
        result.clear();
        auto start=chrono::steady_clock::now();
        result=infer();
        times.push_back(chrono::duration<double,milli>(chrono::steady_clock::now()-start).count());
    }
    auto info=result[0].GetTensorTypeAndShapeInfo();
    if(info.GetElementCount()!=1000 || info.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw runtime_error("Unexpected output tensor");
    const float* logits=result[0].GetTensorData<float>();
    vector<int> ids(1000);
    iota(ids.begin(),ids.end(),0);
    stable_sort(ids.begin(),ids.end(),[&](int a,int b){return logits[a]>logits[b];});
    double total=0;
    for(int i:ids) total+=exp(double(logits[i])-logits[ids[0]]);
    cout<<model.filename().string()<<" | CPU | threads="<<threads<<"\n"<<fixed<<setprecision(4);
    for(int k=0;k<5;k++) {
        int i=ids[k];
        cout<<i<<"  "<<labels[i]<<"  "<<100*exp(double(logits[i])-logits[ids[0]])/total<<"%\n";
    }
    sort(times.begin(),times.end());
    cout<<"Inference ("<<runs<<" runs): mean "<<accumulate(times.begin(),times.end(),0.)/runs<<" ms";
    if(runs>1) cout<<", P95 "<<times[int(ceil(.95*runs))-1]<<" ms";
    cout<<endl;
    return 0;
} catch(const exception& e) {
    cerr<<"Error: "<<e.what()<<endl;
    return 1;
}
