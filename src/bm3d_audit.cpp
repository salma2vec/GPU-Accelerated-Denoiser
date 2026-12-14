#include "profile.hpp"
#include "risk.hpp"
#include "vst.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
double number(const std::string& text) {
    std::size_t used=0;const double value=std::stod(text,&used);
    if(used!=text.size()||!std::isfinite(value))throw std::invalid_argument("invalid finite number");return value;
}
struct Image {int width,height;std::vector<float> pixels;};
Image read_image(const std::string& path) {
    if(std::filesystem::file_size(path)>32*1024*1024)throw std::invalid_argument("image exceeds 32 MiB");
    std::ifstream input(path);std::string line;
    if(!std::getline(input,line)||line!="BM3D_FLOAT_IMAGE_V1")throw std::invalid_argument("image header must be BM3D_FLOAT_IMAGE_V1");
    if(!std::getline(input,line))throw std::invalid_argument("missing image dimensions");
    const auto comma=line.find(',');if(comma==std::string::npos)throw std::invalid_argument("dimensions must be width,height");
    const double width=number(line.substr(0,comma)),height=number(line.substr(comma+1));
    if(width<8||height<8||width>4096||height>4096||std::floor(width)!=width||std::floor(height)!=height||width*height>1048576)
        throw std::invalid_argument("invalid image dimensions; maximum one million pixels");
    Image image{static_cast<int>(width),static_cast<int>(height),{}};
    image.pixels.reserve(static_cast<std::size_t>(width*height));
    for(int y=0;y<image.height;++y){
        if(!std::getline(input,line))throw std::invalid_argument("missing image row");
        std::size_t start=0;
        for(int x=0;x<image.width;++x){
            const auto split=line.find(',',start);
            if((x+1<image.width)!=(split!=std::string::npos))throw std::invalid_argument("wrong image row width");
            const double value=number(line.substr(start,split==std::string::npos?split:split-start));
            if(std::abs(value)>1e6)throw std::invalid_argument("image values exceed magnitude limit");
            image.pixels.push_back(static_cast<float>(value));start=split+1;
        }
    }
    if(std::getline(input,line))throw std::invalid_argument("unexpected trailing image data");
    return image;
}
std::string image_text(const Image& image,const std::vector<float>& values) {
    std::ostringstream out;out<<std::setprecision(9)<<"BM3D_FLOAT_IMAGE_V1\n"<<image.width<<','<<image.height<<'\n';
    for(int y=0;y<image.height;++y){for(int x=0;x<image.width;++x){if(x)out<<',';out<<values[y*image.width+x];}out<<'\n';}return out.str();
}
void write_new(const std::filesystem::path& path,const std::string& content) {
    const std::filesystem::path temporary=path.string()+".partial";
    if(std::filesystem::exists(path)||std::filesystem::exists(temporary))throw std::invalid_argument("output must be new");
    if(!path.parent_path().empty())std::filesystem::create_directories(path.parent_path());
    std::ofstream out(temporary);out<<content;out.close();
    if(!out)throw std::runtime_error("failed to write output");std::filesystem::rename(temporary,path);
}
}
int main(int argc,char**argv) {
    try {
        std::map<std::string,std::string> args;bool select=false;
        for(int i=1;i<argc;++i){
            const std::string key=argv[i];
            if(key=="--select-risk"){if(select)throw std::invalid_argument("duplicate --select-risk");select=true;continue;}
            if(i+1>=argc || (key!="--input"&&key!="--profile"&&key!="--output"&&key!="--report"&&key!="--backend"&&key!="--inverse"&&key!="--probes"&&key!="--epsilon"))
                throw std::invalid_argument("usage: bm3d_audit --input image.csv --profile camera.profile --output signal.csv --report audit.json [--backend cpu|cuda] [--inverse expectation|algebraic] [--select-risk --probes 4 --epsilon .05]");
            if(!args.emplace(key,argv[++i]).second)throw std::invalid_argument("duplicate argument");
        }
        for(const auto& required:{"--input","--profile","--output","--report"})if(!args.count(required))throw std::invalid_argument("missing required input/profile/output/report");
        if(std::filesystem::absolute(args["--output"]).lexically_normal()==std::filesystem::absolute(args["--report"]).lexically_normal())throw std::invalid_argument("image and report outputs must differ");
        if(std::filesystem::exists(args["--output"])||std::filesystem::exists(args["--report"]))throw std::invalid_argument("outputs must be new");
        const std::string backend=args.count("--backend")?args["--backend"]:"cpu",inverse=args.count("--inverse")?args["--inverse"]:"expectation";
        if(backend!="cpu"&&backend!="cuda")throw std::invalid_argument("backend must be cpu or cuda");
        if(inverse!="expectation"&&inverse!="algebraic")throw std::invalid_argument("inverse must be expectation or algebraic");
        const auto selected_backend=backend=="cpu"?bm3d::Backend::cpu:bm3d::Backend::cuda;
        const auto selected_inverse=inverse=="expectation"?bm3d::InverseMode::expectation:bm3d::InverseMode::algebraic;
        if(std::filesystem::file_size(args["--profile"])>65536)throw std::invalid_argument("profile exceeds 64 KiB");
        std::ifstream profile_input(args["--profile"]);if(!profile_input)throw std::runtime_error("cannot open profile");
        const auto profile=bm3d::read_profile(profile_input);const auto image=read_image(args["--input"]);
        auto options=bm3d::unit_noise_options();bm3d::NoiseResult result;bm3d::RiskSelection selection;
        if(select){
            if(profile.model.gain!=0)throw std::invalid_argument("risk selection requires a gain=0 Gaussian profile");
            const double probes=args.count("--probes")?number(args["--probes"]):4;
            if(probes<1||probes>1024||std::floor(probes)!=probes)throw std::invalid_argument("probes must be an integer in1..1024");
            const double epsilon=args.count("--epsilon")?number(args["--epsilon"]):.05;
            const bm3d::VarianceStabilizer transform(profile.model);
            auto normalized=image.pixels;for(auto&value:normalized)value=static_cast<float>(transform.forward(value));
            std::vector<bm3d::OptionCandidate> candidates;
            for(float threshold:{1.8f,2.7f,3.5f}){auto candidate=options;candidate.hard_threshold=threshold;candidates.push_back({std::to_string(threshold),candidate});}
            selection=bm3d::select_options(normalized,image.width,image.height,static_cast<float>(transform.stabilized_sigma()),candidates,{static_cast<int>(probes),epsilon,77},selected_backend);
            result.estimate=selection.selected_result;result.stabilized_noise_sigma=transform.stabilized_sigma();
            for(auto* values:{&result.estimate.basic,&result.estimate.final})for(auto&value:*values)value=static_cast<float>(transform.inverse(value,selected_inverse));
            options=selection.candidates[selection.selected_index].options;
        }else{
            if(args.count("--probes")||args.count("--epsilon"))throw std::invalid_argument("probe options require --select-risk");
            result=bm3d::denoise_noise(image.pixels,image.width,image.height,profile.model,options,selected_backend,selected_inverse);
        }
        std::ostringstream report;report<<std::setprecision(17)<<"{\"schema_version\":1,\"backend\":\""<<backend<<"\",\"width\":"<<image.width<<",\"height\":"<<image.height
            <<",\"noise_model\":{\"gain\":"<<profile.model.gain<<",\"read_sigma\":"<<profile.model.read_sigma<<",\"offset\":"<<profile.model.offset<<"},\"calibration_groups\":"<<profile.calibration_groups
            <<",\"inverse\":\""<<inverse<<"\",\"output_units\":\"latent signal excluding sensor offset\",\"stabilized_sigma\":"<<result.stabilized_noise_sigma
            <<",\"clipped_transform_inputs\":"<<result.clipped_transform_inputs<<",\"asymptotic_inverse_outputs\":"<<result.asymptotic_inverse_outputs<<",\"hard_threshold\":"<<options.hard_threshold;
        if(select){
            report<<",\"risk_domain\":\"normalized iid Gaussian model\",\"selected_candidate\":"<<selection.selected_index<<",\"denoiser_evaluations\":"<<selection.denoiser_evaluations<<",\"candidate_risks\":[";
            for(std::size_t i=0;i<selection.candidates.size();++i){if(i)report<<',';const auto&r=selection.candidates[i];report<<"{\"threshold\":"<<r.options.hard_threshold<<",\"sure_mse\":"<<r.risk.sure_mse<<",\"divergence\":"<<r.risk.divergence_per_pixel<<",\"probe_standard_error\":";if(r.risk.probe_variance_available)report<<r.risk.divergence_standard_error;else report<<"null";report<<'}';}report<<']';
        }
        report<<",\"scope\":\"Numerical denoising diagnostics; no per-image quality guarantee\"}\n";
        write_new(args["--output"],image_text(image,result.estimate.final));
        try{write_new(args["--report"],report.str());}catch(...){std::filesystem::remove(args["--output"]);throw;}
        std::cout<<"Wrote latent-signal image and audit report\n";return 0;
    }catch(const std::exception&error){std::cerr<<error.what()<<'\n';return 2;}
}
