#include "calibration.hpp"
#include "coverage.hpp"
#include "risk.hpp"
#include "vst.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {
void array(std::ostream& out, const std::vector<float>& values) {
    out << '['; bool first=true;
    for (auto value:values) { if (!first) out << ','; first=false; out << value; }
    out << ']';
}
void doubles(std::ostream& out, const std::vector<double>& values) {
    out << '['; bool first=true;
    for (auto value:values) { if (!first) out << ','; first=false; out << value; }
    out << ']';
}
std::vector<float> phantom(int kind) {
    std::vector<float> image(256);
    for (int y=0;y<16;++y) for(int x=0;x<16;++x)
        image[y*16+x]=kind==0?12.f:kind==1?(x<8?2.f:25.f):1.f+1.5f*x+.4f*y;
    return image;
}
double mse(const std::vector<float>& a,const std::vector<float>& b) {
    double total=0;for(std::size_t i=0;i<a.size();++i){const double d=static_cast<double>(a[i])-b[i];total+=d*d;}return total/a.size();
}
}
int main(int argc,char**argv) {
    try {
        if(argc!=3 || std::string(argv[1])!="--output") throw std::invalid_argument("usage: bm3d_noise_benchmark --output results.json");
        const std::filesystem::path output=argv[2],temporary=output.string()+".partial";
        if(std::filesystem::exists(output)||std::filesystem::exists(temporary)) throw std::invalid_argument("output must be new");
        if(!output.parent_path().empty())std::filesystem::create_directories(output.parent_path());
        std::ofstream out(temporary);if(!out)throw std::runtime_error("cannot create result file");
        out<<std::setprecision(17)<<"{\"schema_version\":1,\"backend\":\"cpu\",\"cuda_available\":"<<(bm3d::cuda_available()?"true":"false")
           <<",\"compiler\":\""<<__VERSION__<<"\",\"width\":16,\"height\":16,\"peak\":32,\"calibrations\":[";
        const std::vector<bm3d::NoiseModel> models{{1.,.5,2.},{2.,2.,8.},{.25,.1,1.}};
        std::vector<bm3d::NoiseModel> fitted;
        for(std::size_t model=0;model<models.size();++model){
            std::vector<bm3d::FlatObservation> levels;unsigned level=0;
            for(float signal:{0.f,1.f,4.f,16.f,64.f,128.f})
                levels.push_back(bm3d::flat_observation(bm3d::simulate_noise(std::vector<float>(8192,signal),models[model],300+model*100+level++)));
            const auto fit=bm3d::fit_noise(levels,models[model].offset);fitted.push_back(fit.model);
            if(model)out<<',';
            out<<"{\"model\":"<<model<<",\"true_gain\":"<<models[model].gain<<",\"true_read_sigma\":"<<models[model].read_sigma
               <<",\"offset\":"<<models[model].offset<<",\"fitted_gain\":"<<fit.model.gain<<",\"fitted_read_sigma\":"<<fit.model.read_sigma
               <<",\"residual_rmse\":"<<fit.residual_rmse<<",\"groups\":[";
            for(std::size_t i=0;i<levels.size();++i){if(i)out<<',';out<<"{\"seed\":"<<300+model*100+i<<",\"samples\":"<<levels[i].samples
                <<",\"mean\":"<<levels[i].mean<<",\"variance\":"<<levels[i].variance<<",\"predicted\":"<<fit.predicted_variances[i]<<'}';}
            out<<"]}";
        }
        auto options=bm3d::unit_noise_options();options.search_radius=3;options.stride=4;options.max_group=8;
        out<<"],\"quality\":[";bool first=true;
        for(std::size_t model=0;model<models.size();++model)for(int kind=0;kind<3;++kind)for(unsigned seed=1001;seed<=1004;++seed){
            const auto clean=phantom(kind),observed=bm3d::simulate_noise(clean,models[model],seed);
            auto centered=observed;for(auto&v:centered)v-=static_cast<float>(models[model].offset);
            const double mean=std::max(0.,std::accumulate(centered.begin(),centered.end(),0.)/centered.size());
            const float sigma=static_cast<float>(std::sqrt(models[model].variance(mean)));
            auto global_options=options;global_options.hard_match_mse*=sigma*sigma;global_options.wiener_match_mse*=sigma*sigma;
            const auto baseline=bm3d::denoise(centered,16,16,sigma,global_options);
            const auto start=std::chrono::steady_clock::now();
            const auto known=bm3d::denoise_noise(observed,16,16,models[model],options);
            const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            const auto calibrated=bm3d::denoise_noise(observed,16,16,fitted[model],options);
            const auto algebraic=bm3d::denoise_noise(observed,16,16,models[model],options,bm3d::Backend::cpu,bm3d::InverseMode::algebraic);
            if(!first)out<<',';first=false;
            out<<"{\"model\":"<<model<<",\"phantom\":"<<kind<<",\"seed\":"<<seed<<",\"noisy_psnr\":"<<bm3d::psnr(clean,centered,32)
               <<",\"global_gaussian_psnr\":"<<bm3d::psnr(clean,baseline.final,32)<<",\"vst_known_psnr\":"<<bm3d::psnr(clean,known.estimate.final,32)
               <<",\"vst_calibrated_psnr\":"<<bm3d::psnr(clean,calibrated.estimate.final,32)<<",\"vst_algebraic_psnr\":"<<bm3d::psnr(clean,algebraic.estimate.final,32)
               <<",\"known_seconds\":"<<seconds<<",\"clipped_transform_inputs\":"<<known.clipped_transform_inputs;
            if(seed==1001){out<<",\"clean\":";array(out,clean);out<<",\"observed_centered\":";array(out,centered);out<<",\"estimate\":";array(out,known.estimate.final);}
            out<<'}';
        }
        out<<"],\"risk_selection\":[";first=true;
        auto gaussian_options=options;gaussian_options.hard_match_mse*=9;gaussian_options.wiener_match_mse*=9;
        std::vector<bm3d::OptionCandidate> candidates;
        for(float threshold:{1.8f,2.7f,3.5f}){auto candidate=gaussian_options;candidate.hard_threshold=threshold;candidates.push_back({std::to_string(threshold),candidate});}
        for(int kind:{0,1})for(unsigned seed=5001;seed<=5004;++seed){
            const auto clean=phantom(kind),observed=bm3d::simulate_noise(clean,{0,3,0},seed);
            const auto selected=bm3d::select_options(observed,16,16,3,candidates,{4,.15,77});
            if(!first)out<<',';first=false;
            out<<"{\"phantom\":"<<kind<<",\"seed\":"<<seed<<",\"selected\":"<<selected.selected_index<<",\"evaluations\":"<<selected.denoiser_evaluations<<",\"candidates\":[";
            for(std::size_t i=0;i<candidates.size();++i){
                if(i)out<<',';const auto actual=bm3d::denoise(observed,16,16,3,candidates[i].options);
                out<<"{\"hard_threshold\":"<<candidates[i].options.hard_threshold<<",\"sure_mse\":"<<selected.candidates[i].risk.sure_mse
                   <<",\"actual_mse\":"<<mse(clean,actual.final)<<",\"divergence\":"<<selected.candidates[i].risk.divergence_per_pixel
                   <<",\"probe_standard_error\":"<<selected.candidates[i].risk.divergence_standard_error<<",\"probe_divergences\":";
                doubles(out,selected.candidates[i].risk.probe_divergences);out<<'}';
            }out<<"]}";
        }
        const auto clean=phantom(1);
        std::vector<bm3d::ResidualExample> calibration,heldout;
        for(unsigned seed=10000;seed<10019;++seed){auto observed=bm3d::simulate_noise(clean,models[0],seed);calibration.push_back({std::to_string(seed),clean,bm3d::denoise_noise(observed,16,16,models[0],options).estimate.final});}
        for(unsigned seed=20000;seed<20040;++seed){auto observed=bm3d::simulate_noise(clean,models[0],seed);heldout.push_back({std::to_string(seed),clean,bm3d::denoise_noise(observed,16,16,models[0],options).estimate.final});}
        const auto calibrated=bm3d::calibrate_residuals(calibration,.1);const auto audit=bm3d::audit_coverage(calibrated,heldout);
        out<<"],\"coverage\":{\"model\":0,\"phantom\":1,\"calibration_seed_start\":10000,\"calibration_count\":19,\"test_seed_start\":20000,\"test_count\":40,\"alpha\":0.1,\"rank\":"<<calibrated.order_rank
           <<",\"radius\":"<<*calibrated.radius<<",\"covered\":"<<audit.covered<<",\"calibration_scores\":";doubles(out,calibrated.sorted_scores);
        out<<",\"heldout_scores\":";doubles(out,audit.scores);out<<"},\"scope\":\"Synthetic independent noise; fixed 16x16 phantoms; CPU only; no natural-image or GPU performance claim\"}\n";
        out.close();if(!out)throw std::runtime_error("failed to finish result artifact");
        std::filesystem::rename(temporary,output);
        std::cout<<"Wrote 36 quality rows, 8 risk-selection rows and 59 residual-calibration images\n";
    }catch(const std::exception&error){std::cerr<<error.what()<<'\n';return 2;}
}
