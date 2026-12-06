// Modified: 2026-10-13 Asia/Shanghai - full public circuit probes supplement primitive prices.
#pragma once
#include "layout_cost.h"

// Included after the application's legacy helpers are declared. No private
// features, encrypted weights, or decrypted values enter this calibration.
void CalibrateLayoutCosts(
    CryptoContext<DCRTPoly> cc, const PublicKey<DCRTPoly>& publicKey,
    const ckks_cluster::JointLayout& layout, Plaintext sampleMask, Plaintext slotMask,
    uint32_t degree, double alpha, const std::string& fingerprint, const fs::path& output) {
    using Cipher = Ciphertext<DCRTPoly>;
    std::vector<double> publicFeature(layout.slots,0.125), publicWeight(layout.slots,0.5);
    auto featurePlain=cc->MakeCKKSPackedPlaintext(publicFeature,1,0,nullptr,layout.slots);
    auto weightPlain=cc->MakeCKKSPackedPlaintext(publicWeight,1,0,nullptr,layout.slots);
    auto feature=cc->Encrypt(publicKey,featurePlain);
    auto fresh=cc->Encrypt(publicKey,weightPlain);
    auto weight=cc->EvalBootstrap(fresh);
    auto masked=cc->EvalMult(weight,sampleMask);
    auto denominator=ManualRotateSum(cc,masked,layout.sumSlots);
    auto isolatedDenominator=cc->EvalMult(denominator,slotMask);
    std::vector<double> padding(layout.slots,layout.paddingValue);padding[0]=0;
    auto paddingPlain=cc->MakeCKKSPackedPlaintext(
        padding,isolatedDenominator->GetNoiseScaleDeg(),isolatedDenominator->GetLevel(),nullptr,layout.slots);
    auto padded=cc->EvalAdd(isolatedDenominator,paddingPlain);
    auto weighted=cc->EvalMult(masked,feature);
    auto numerator=ManualRotateSum(cc,weighted,layout.sumSlots);
    auto isolatedNumerator=cc->EvalMult(numerator,slotMask);
    auto inv=[](double x){return 1/x;};
    auto inverseLegacy=EvalChebyshevFunctionGPU(cc,inv,denominator,layout.inverseLower,layout.inverseUpper,degree);
    auto inverseJoint=EvalChebyshevFunctionGPU(cc,inv,padded,layout.inverseLower,layout.inverseUpper,degree);
    auto normalizedLegacy=cc->EvalMult(numerator,inverseLegacy);
    auto normalizedJoint=cc->EvalMult(isolatedNumerator,inverseJoint);
    auto placedLegacy=cc->EvalMult(normalizedLegacy,slotMask);
    auto placedJoint=cc->EvalMult(normalizedJoint,slotMask);
    EvictReusableFeatureFromGPU(cc,feature);
    struct Probe { std::string name;Cipher input;std::function<Cipher()> operation; };
    auto plus=[cc](const Cipher& a,const Cipher& b){return cc->EvalAdd(a,b);};
    std::vector<Probe> probes={
        {"sample_mask",weight,[&]{return cc->EvalMult(weight,sampleMask);}},
        {"weight_sum_rotate",masked,[&]{return cc->EvalRotate(masked,1);}},
        {"weight_sum_add",masked,[&]{return plus(masked,masked);}},
        {"feature_stream",masked,[&]{auto x=cc->EvalMult(masked,feature);EvictReusableFeatureFromGPU(cc,feature);return x;}},
        {"feature_sum_rotate",weighted,[&]{return cc->EvalRotate(weighted,1);}},
        {"feature_sum_add",weighted,[&]{return plus(weighted,weighted);}},
        {"inverse_legacy",denominator,[&]{return EvalChebyshevFunctionGPU(cc,inv,denominator,layout.inverseLower,layout.inverseUpper,degree);}},
        {"inverse_joint",padded,[&]{return EvalChebyshevFunctionGPU(cc,inv,padded,layout.inverseLower,layout.inverseUpper,degree);}},
        {"normalize_legacy",numerator,[&]{return cc->EvalMult(numerator,inverseLegacy);}},
        {"normalize_joint",isolatedNumerator,[&]{return cc->EvalMult(isolatedNumerator,inverseJoint);}},
        {"isolate_legacy",normalizedLegacy,[&]{return cc->EvalMult(normalizedLegacy,slotMask);}},
        {"isolate_numerator",numerator,[&]{return cc->EvalMult(numerator,slotMask);}},
        {"isolate_denominator",denominator,[&]{return cc->EvalMult(denominator,slotMask);}},
        {"place_legacy",placedLegacy,[&]{return cc->EvalRotate(placedLegacy,-1);}},
        {"place_numerator",isolatedNumerator,[&]{return cc->EvalRotate(isolatedNumerator,-1);}},
        {"place_denominator",isolatedDenominator,[&]{return cc->EvalRotate(isolatedDenominator,-1);}},
        {"place_group",placedJoint,[&]{return cc->EvalRotate(placedJoint,-1);}},
        {"merge_legacy",placedLegacy,[&]{return plus(placedLegacy,placedLegacy);}},
        {"merge_joint",isolatedNumerator,[&]{return plus(isolatedNumerator,isolatedNumerator);}},
        {"merge_group",placedJoint,[&]{return plus(placedJoint,placedJoint);}},
        {"coordinate_mask",normalizedJoint,[&]{return cc->EvalMult(normalizedJoint,slotMask);}},
        {"padding",isolatedDenominator,[&]{auto pt=cc->MakeCKKSPackedPlaintext(
            padding,isolatedDenominator->GetNoiseScaleDeg(),isolatedDenominator->GetLevel(),nullptr,layout.slots);
            return cc->EvalAdd(isolatedDenominator,pt);}},
        {"finish_legacy",placedLegacy,[&]{return cc->EvalBootstrap(plus(cc->EvalMult(weight,1-alpha),cc->EvalMult(placedLegacy,alpha)));}},
        {"finish_joint",placedJoint,[&]{return cc->EvalBootstrap(plus(cc->EvalMult(weight,1-alpha),cc->EvalMult(placedJoint,alpha)));}}
    };
    std::ofstream f(output);
    if(!f)throw std::runtime_error("Cannot write layout profile.");
    f<<"schema,fingerprint,op,seconds,sd,level,noise_scale_degree\n";
    for(auto& p:probes) {
        // One warmup and three retained measurements. Inputs are immutable;
        // stream probes explicitly evict the reusable public feature each time.
        {auto warm=p.operation();cc->Synchronize();}
        std::vector<double> times;
        for(int repetition=0;repetition<3;++repetition) {
            cc->Synchronize();auto start=std::chrono::steady_clock::now();
            auto result=p.operation();cc->Synchronize();
            times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
        }
        double mean=(times[0]+times[1]+times[2])/3,variance=0;
        for(double t:times)variance+=(t-mean)*(t-mean)/2;
        f<<std::setprecision(17)<<"level-v1,"<<fingerprint<<','<<p.name<<','<<mean<<','<<std::sqrt(variance)
         <<','<<p.input->GetLevel()<<','<<p.input->GetNoiseScaleDeg()<<'\n';
        std::cout<<"LAYOUT_PROBE "<<p.name<<" seconds="<<mean<<" level="<<p.input->GetLevel()<<std::endl;
    }
    f.flush();if(!f)throw std::runtime_error("Failed writing layout profile.");
}

// These probes execute the production update functions, including feature
// eviction, all actual rotation keys, masks, polynomial, damping and bootstrap.
// The private data vector is deliberately absent from the signature.
void CalibratePublicUpdatePipelines(
    CryptoContext<DCRTPoly> cc,const PublicKey<DCRTPoly>& publicKey,
    const ckks_cluster::JointLayout& layout,Plaintext sampleMask,Plaintext slotMask,
    uint32_t degree,double alpha,const std::string& fingerprint,const fs::path& output,
    const PublicApproximationBounds& bounds,uint32_t expDegree,std::vector<Plaintext>& coordinateMasks,
    const std::string& selectedMode,size_t selectedGroupSize) {
    using namespace ckks_cluster;
    using Cipher=Ciphertext<DCRTPoly>;
    std::vector<Cipher> features,weights;
    for(size_t j=0;j<layout.dimensions;++j) {
        std::vector<double> values(layout.slots,0);
        for(size_t i=0;i<layout.samples;++i)values[i]=0.125+0.001*j+0.0001*(i%7);
        auto pt=cc->MakeCKKSPackedPlaintext(values,1,0,nullptr,layout.slots);
        features.push_back(cc->Encrypt(publicKey,pt));
        EvictReusableFeatureFromGPU(cc,features.back());
    }
    std::vector<double> oldValues(layout.slots,0);
    for(size_t q=0;q<layout.coordinates;++q)oldValues[q]=0.125;
    auto oldPlain=cc->MakeCKKSPackedPlaintext(oldValues,1,0,nullptr,layout.slots);
    auto oldFresh=cc->Encrypt(publicKey,oldPlain);
    auto old=oldFresh;
    auto inv=[](double x){return 1/x;};
    auto candidates=PredictLayouts(layout,CostProfile::Read(output.string(),fingerprint),alpha,
                                   cc->GetRingDimension(),1,1000000);
    candidates.erase(std::remove_if(candidates.begin(),candidates.end(),[&](const auto& c){
        return c.mode!=selectedMode||(c.mode=="grouped"&&c.groupSize!=selectedGroupSize);
    }),candidates.end());
    if(candidates.size()!=1)throw std::runtime_error("Calibration must measure exactly one production layout per process.");
    // A single trace stream is kept outside timed regions, like production.
    std::ofstream trace(output.parent_path()/"layout_calibration_levels.csv");
    trace<<"iteration,normalization,stage,level,noise_scale_degree\n";
    std::vector<std::unique_ptr<JointFidesBackend>> globals;
    std::vector<std::vector<JointFidesBackend>> groups(candidates.size());
    std::vector<Cipher> states(candidates.size(),old);
    for(size_t index=0;index<candidates.size();++index) {
        const auto& c=candidates[index];
        if(c.mode=="legacy"){globals.push_back(nullptr);continue;}
        globals.push_back(std::make_unique<JointFidesBackend>(cc,sampleMask,slotMask,layout,inv,degree,
            lbcrypto::GetDepthByDegree(degree),[cc](const Cipher& x){EvictReusableFeatureFromGPU(cc,x);},trace,c.mode));
        if(c.mode=="grouped")for(size_t first=0;first<layout.clusters;first+=c.groupSize) {
            JointLayout local(layout.samples,layout.dimensions,std::min(c.groupSize,layout.clusters-first),
                              layout.slots,layout.inverseLower,layout.inverseUpper);
            groups[index].emplace_back(cc,sampleMask,slotMask,local,inv,degree,lbcrypto::GetDepthByDegree(degree),
                [cc](const Cipher& x){EvictReusableFeatureFromGPU(cc,x);},trace,c.mode,
                "g"+std::to_string(first/c.groupSize)+"_");
        }
    }
    auto update=[&](size_t index,int repetition) {
        const auto& c=candidates[index];NormalizationStats stats;
        if(globals[index])globals[index]->setIteration(repetition);
        for(auto& backend:groups[index])backend.setIteration(repetition);
        Cipher result;
        if(c.mode=="legacy") {
            int bootstraps=0;
            result=UpdateCentroidsPackedVectorBootstrap(cc,features,weights,states[index],sampleMask,slotMask,
                layout.samples,inv,layout.inverseLower,layout.inverseUpper,degree,alpha,true,bootstraps,
                layout.dimensions,layout.clusters,stats);
        }else if(c.mode=="joint")
            result=UpdateCentroidsJoint(*globals[index],features,weights,states[index],layout,alpha,true,stats);
        else result=GroupedCentroidUpdate(*globals[index],groups[index],features,weights,states[index],layout,c.groupSize,alpha,true,stats);
        if(stats.inverseEvaluations!=c.counts.inverseEvaluations||stats.normalizationMults!=c.counts.normalizationMults||
           stats.rotations!=c.counts.rotations||stats.plaintextMults!=c.counts.plaintextMults||
           stats.additions!=c.counts.additions||stats.paddingAdditions!=c.counts.paddingAdditions||
           stats.weightedFeatureMults!=c.counts.weightedFeatureMults||stats.scalarMults!=c.counts.scalarMults||
           stats.centroidBootstraps!=1)throw std::runtime_error("Public pipeline counters differ from production model.");
        return result;
    };
    const std::function<double(double)> expFunc=[gamma=bounds.gamma](double x){return std::exp(-gamma*x);};
    auto prepare=[&](size_t index) {
        // Reproduce the immediately preceding production weight circuit on
        // public inputs. Metadata alone did not reproduce its residency/cache
        // state in the first trial. Its cost is recorded, outside update timing.
        weights.clear();cc->Synchronize();auto start=std::chrono::steady_clock::now();int bootstraps=0;
        weights=ComputePackedWeights(cc,features,states[index],coordinateMasks,layout.sumSlots,expFunc,
            bounds.expLower,bounds.expUpper,expDegree,true,bootstraps,layout.dimensions,layout.clusters);
        cc->Synchronize();
        if(bootstraps!=static_cast<int>(layout.clusters))throw std::runtime_error("Public weight preconditioner changed bootstraps.");
        return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    };
    for(size_t i=0;i<candidates.size();++i){prepare(i);auto warm=update(i,-1);cc->Synchronize();states[i]=warm;}
    old.reset();oldFresh.reset();oldPlain.reset(); // Match production: initial state/plaintext no longer live.
    std::vector<std::vector<double>> times(candidates.size());
    std::ofstream raw(output.parent_path()/"layout_pipeline_samples.csv");
    raw<<"mode,group_size,repetition,order,seconds,preceding_weight_seconds\n";
    // Rotate execution order; one warmup per layout then five retained rounds.
    // Constants, repetition count and selection rule are fixed before real runs.
    for(int repetition=0;repetition<5;++repetition)for(size_t order=0;order<candidates.size();++order) {
        size_t index=(order+repetition)%candidates.size();
        double weightSeconds=prepare(index);
        cc->Synchronize();auto start=std::chrono::steady_clock::now();
        auto result=update(index,repetition);cc->Synchronize();
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        states[index]=result;
        times[index].push_back(seconds);
        raw<<std::setprecision(17)<<candidates[index].mode<<','<<candidates[index].groupSize<<','<<repetition<<','<<order<<','<<seconds<<','<<weightSeconds<<'\n';
    }
    raw.flush();trace.flush();
    if(!raw||!trace)throw std::runtime_error("Failed writing public pipeline evidence.");
    // Preserve operation prices as diagnostics, but use measured full circuits
    // for selection. A missing shape/candidate never silently extrapolates.
    std::ifstream source(output);std::vector<std::string> lines;std::string line;
    while(std::getline(source,line)) {
        if(line.rfind("level-v1,",0)==0)line.replace(0,8,"pipeline-v5");
        lines.push_back(line);
    }
    source.close();std::ofstream target(output,std::ios::trunc);
    for(const auto& row:lines)target<<row<<'\n';
    for(size_t index=0;index<candidates.size();++index) {
        double mean=0,variance=0;for(double t:times[index])mean+=t/5;
        for(double t:times[index])variance+=(t-mean)*(t-mean)/4;
        const auto& c=candidates[index];auto op="pipeline_"+c.mode+(c.mode=="grouped"?"_g"+std::to_string(c.groupSize):"");
        target<<std::setprecision(17)<<"pipeline-v5,"<<fingerprint<<','<<op<<','<<mean<<','<<std::sqrt(variance)<<','
              <<states[index]->GetLevel()<<','<<states[index]->GetNoiseScaleDeg()<<'\n';
        std::cout<<"LAYOUT_PIPELINE "<<op<<" mean="<<mean<<" sd="<<std::sqrt(variance)<<std::endl;
    }
    target.flush();if(!target)throw std::runtime_error("Failed writing full-circuit profile.");
}

double PublicFreeGpuMiB(const std::vector<GpuDeviceInfo>& selected) {
    FILE* process=popen("nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits 2>/dev/null","r");
    if(!process)throw std::runtime_error("Cannot query public VRAM budget.");
    std::map<std::string,double> free;
    char line[256];
    try {
        while(fgets(line,sizeof(line),process)) {
            std::stringstream ss(line);std::string uuid,memory;
            if(!std::getline(ss,uuid,',')||!std::getline(ss,memory))throw std::runtime_error("Invalid VRAM query.");
            free[uuid]=std::stod(memory);
        }
    }catch(...){pclose(process);throw;}
    if(pclose(process)!=0)throw std::runtime_error("Public VRAM query failed.");
    double result=std::numeric_limits<double>::infinity();
    for(const auto& d:selected) {
        if(!free.count(d.uuid))throw std::runtime_error("Selected GPU missing from public VRAM query.");
        result=std::min(result,free.at(d.uuid));
    }
    return result;
}
