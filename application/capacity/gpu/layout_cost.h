// Modified: 2026-10-13 Asia/Shanghai - full-circuit public calibration and uncertainty-aware selection.
#pragma once
#include "joint_normalization.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

namespace ckks_cluster {
inline size_t BitCount(size_t x) { size_t n=0; for(;x;x>>=1)n+=x&1; return n; }
inline size_t PlacementRotations(size_t count) {
    size_t r=0; for(size_t i=0;i<count;++i)r+=BitCount(i); return r;
}
struct LayoutCandidate {
    std::string mode;
    size_t groupSize=0, groups=0;
    NormalizationStats counts;
    std::map<std::string,double> operations;
    double seconds=0, requiredMiB=0, primitiveSeconds=0, sd=0;
    size_t measurements=0;
    bool feasible=true;
};
inline const std::vector<std::string>& CostOperations() {
    static const std::vector<std::string> names={"sample_mask","weight_sum_rotate","weight_sum_add",
      "feature_stream","feature_sum_rotate","feature_sum_add","inverse_legacy","inverse_joint",
      "normalize_legacy","normalize_joint","isolate_legacy","isolate_numerator","isolate_denominator",
      "place_legacy","place_numerator","place_denominator","place_group","merge_legacy","merge_joint",
      "merge_group","coordinate_mask","padding","finish_legacy","finish_joint"};
    return names;
}
struct CostProfile {
    std::map<std::string,double> seconds;
    std::map<std::string,double> deviations;
    bool pipeline=false;
    std::string fingerprint;
    static CostProfile Read(const std::string& path,const std::string& expected) {
        std::ifstream f(path);
        if(!f)throw std::runtime_error("Cannot read --layout-profile.");
        std::string line;
        std::getline(f,line);
        if(line!="schema,fingerprint,op,seconds,sd,level,noise_scale_degree")
            throw std::runtime_error("Invalid layout profile header.");
        CostProfile p; p.fingerprint=expected;
        while(std::getline(f,line)) {
            if(line.empty())continue;
            std::stringstream ss(line); std::vector<std::string> fields;
            std::string x; while(std::getline(ss,x,','))fields.push_back(x);
            if(fields.size()!=7||(fields[0]!="level-v1"&&fields[0]!="pipeline-v5")||fields[1]!=expected)
                throw std::runtime_error("Profile does not match GPU/driver/CKKS/library context.");
            if(!p.seconds.empty()&&p.pipeline!=(fields[0]=="pipeline-v5"))
                throw std::runtime_error("Mixed layout profile schemas.");
            p.pipeline=fields[0]=="pipeline-v5";
            size_t used=0;double value=std::stod(fields[3],&used);
            size_t sdUsed=0;double sd=std::stod(fields[4],&sdUsed);
            size_t levelUsed=0,scaleUsed=0;
            auto level=std::stoul(fields[5],&levelUsed),scale=std::stoul(fields[6],&scaleUsed);
            const bool pipelineOp=p.pipeline&&(fields[2]=="pipeline_legacy"||fields[2]=="pipeline_joint"||
                (fields[2].rfind("pipeline_grouped_g",0)==0&&fields[2].size()>18&&
                 fields[2].find_first_not_of("0123456789",18)==std::string::npos&&fields[2][18]!='0'));
            if(used!=fields[3].size()||!std::isfinite(value)||value<=0||
                sdUsed!=fields[4].size()||!std::isfinite(sd)||sd<0||
                levelUsed!=fields[5].size()||scaleUsed!=fields[6].size()||level>=38||(scale!=1&&scale!=2)||
                p.seconds.count(fields[2])||
                (!pipelineOp&&std::find(CostOperations().begin(),CostOperations().end(),fields[2])==CostOperations().end()))
                throw std::runtime_error("Invalid or duplicate profile operation cost.");
            p.seconds[fields[2]]=value;
            p.deviations[fields[2]]=sd;
        }
        for(const auto& op:CostOperations())if(!p.seconds.count(op))throw std::runtime_error("Incomplete layout cost profile.");
        if(p.pipeline&&(!p.seconds.count("pipeline_legacy")||!p.seconds.count("pipeline_joint")))
            throw std::runtime_error("Incomplete full-circuit profile.");
        return p;
    }
};
inline LayoutCandidate BuildLayoutCandidate(const JointLayout& l,const std::string& mode,
                                             size_t groupSize,double alpha,size_t ringDim,
                                             size_t deviceCount,double availableMiB) {
    if(mode!="legacy"&&mode!="joint"&&mode!="grouped")throw std::invalid_argument("Invalid candidate mode.");
    if(!deviceCount||!std::isfinite(availableMiB)||availableMiB<0||!std::isfinite(alpha)||alpha<=0||alpha>1)
        throw std::invalid_argument("Invalid public resource budget.");
    LayoutCandidate c; c.mode=mode;
    c.groupSize=mode=="legacy"?1:mode=="joint"?l.clusters:groupSize;
    if(!c.groupSize||c.groupSize>l.clusters)throw std::invalid_argument("Group size exceeds K.");
    c.groups=(l.clusters+c.groupSize-1)/c.groupSize;
    auto& o=c.operations;
    for(const auto& name:CostOperations())o[name]=0;
    size_t logSum=0;for(size_t step=1;step<l.sumSlots;step*=2)++logSum;
    o["sample_mask"]=l.clusters;
    o["weight_sum_rotate"]=o["weight_sum_add"]=l.clusters*logSum;
    o["feature_stream"]=l.coordinates;
    o["feature_sum_rotate"]=o["feature_sum_add"]=l.coordinates*logSum;
    c.counts.weightedFeatureMults=l.coordinates;
    c.counts.scalarMults=alpha<1?2:0; c.counts.centroidBootstraps=1;
    const size_t sumOps=(l.clusters+l.coordinates)*logSum;
    c.counts.rotations=sumOps;c.counts.additions=sumOps+(alpha<1);
    if(mode=="legacy") {
        c.counts.inverseEvaluations=l.clusters;c.counts.normalizationMults=l.coordinates;
        c.counts.plaintextMults=l.clusters+l.coordinates;
        c.counts.rotations+=PlacementRotations(l.coordinates);
        c.counts.additions+=l.coordinates-1;
        o["inverse_legacy"]=l.clusters;o["normalize_legacy"]=l.coordinates;
        o["isolate_legacy"]=l.coordinates;o["place_legacy"]=PlacementRotations(l.coordinates);
        o["merge_legacy"]=l.coordinates-1;o["finish_legacy"]=1;
    }else {
        c.counts.inverseEvaluations=c.groups;c.counts.normalizationMults=c.groups;
        c.counts.plaintextMults=2*l.clusters+l.coordinates+c.groups;
        o["inverse_joint"]=o["normalize_joint"]=o["coordinate_mask"]=c.groups;
        o["isolate_denominator"]=l.clusters;o["isolate_numerator"]=l.coordinates;
        for(size_t first=0;first<l.clusters;first+=c.groupSize) {
            size_t coordinates=std::min(c.groupSize,l.clusters-first)*l.dimensions;
            size_t r=PlacementRotations(coordinates);
            o["place_numerator"]+=r;o["place_denominator"]+=r;
            o["merge_joint"]+=2*(coordinates-1);
            c.counts.rotations+=2*r;c.counts.additions+=2*(coordinates-1);
            if(coordinates<l.slots){++c.counts.paddingAdditions;++o["padding"];}
            if(first){size_t shift=BitCount(first*l.dimensions);o["place_group"]+=shift;
                c.counts.rotations+=shift;++o["merge_group"];++c.counts.additions;}
        }
        o["finish_joint"]=1;
    }
    // Conservative planning proxy, not a measured peak or GPU reservation.
    // Start with the largest validated preflight for this slots/device class;
    // add live normalization accumulators and masks. Grouping also retains the
    // global accumulator, so it is not assumed to save memory automatically.
    double base=l.slots<=256?(deviceCount==1?22920:16352):22000;
    double extraCts=mode=="legacy"?0:mode=="joint"?2:3;
    double activeCipherMiB=2.0*ringDim*17*8/(1024*1024*deviceCount);
    double masks=mode=="legacy"?0:mode=="joint"?16:48;
    c.requiredMiB=base+extraCts*activeCipherMiB+masks/deviceCount;
    c.requiredMiB+=32*std::max<double>(0,double(l.dimensions)-(l.slots<=256?13:30))/deviceCount;
    c.requiredMiB+=32*std::max<double>(0,double(l.clusters)-3)/deviceCount;
    c.feasible=availableMiB>=c.requiredMiB;
    return c;
}
inline std::vector<LayoutCandidate> PredictLayouts(const JointLayout& l,const CostProfile& p,
    double alpha,size_t ringDim,size_t deviceCount,double availableMiB) {
    std::vector<LayoutCandidate> result;
    result.push_back(BuildLayoutCandidate(l,"legacy",1,alpha,ringDim,deviceCount,availableMiB));
    result.push_back(BuildLayoutCandidate(l,"joint",l.clusters,alpha,ringDim,deviceCount,availableMiB));
    for(size_t g=1;g<l.clusters;++g)
        result.push_back(BuildLayoutCandidate(l,"grouped",g,alpha,ringDim,deviceCount,availableMiB));
    for(auto& c:result) {
        for(const auto& [name,count]:c.operations)c.primitiveSeconds+=count*p.seconds.at(name);
        c.seconds=c.primitiveSeconds;
        if(p.pipeline) {
            const auto key="pipeline_"+c.mode+(c.mode=="grouped"?"_g"+std::to_string(c.groupSize):"");
            if(!p.seconds.count(key))throw std::runtime_error("Missing measured candidate; no primitive fallback.");
            c.seconds=p.seconds.at(key);c.sd=p.deviations.at(key);c.measurements=5;
        }
    }
    if(p.pipeline&&p.seconds.size()!=CostOperations().size()+result.size())
        throw std::runtime_error("Full-circuit profile contains a different candidate set.");
    return result;
}
inline size_t ChooseLayout(const std::vector<LayoutCandidate>& candidates) {
    auto guardedCost=[](const LayoutCandidate& c) {
        return c.seconds+(c.measurements?2.776*c.sd/std::sqrt(double(c.measurements)):0);
    };
    size_t best=candidates.size();
    for(size_t i=0;i<candidates.size();++i)
        if(candidates[i].feasible&&(best==candidates.size()||guardedCost(candidates[i])<guardedCost(candidates[best])))best=i;
    if(best==candidates.size())throw std::runtime_error("No layout meets the public VRAM budget; no hidden fallback.");
    // v1 keeps its historical rule. v2 requires a measured benefit above a 1%
    // practical floor and a conservative t(4) uncertainty band (five repeats).
    for(size_t i=0;i<candidates.size();++i)
        if(candidates[i].mode=="legacy"&&candidates[i].feasible) {
            const auto& b=candidates[best];const auto& base=candidates[i];
            const double margin=b.measurements&&base.measurements?
                std::max(0.01*base.seconds,2.776*std::sqrt(b.sd*b.sd/b.measurements+base.sd*base.sd/base.measurements)):
                0.05*base.seconds;
            if(base.seconds-b.seconds<=margin)return i;
        }
    return best;
}
inline void WriteLayoutCandidates(const std::string& path,const std::vector<LayoutCandidate>& c,size_t selected) {
    std::ofstream f(path);
    if(!f)throw std::runtime_error("Cannot write layout candidates.");
    f<<"mode,group_size,groups,predicted_centroid_seconds_per_round,required_mib_per_gpu,feasible,selected,inverse_calls,normalization_mults,weighted_feature_mults,rotations,masks,additions,padding_additions,centroid_bootstraps,primitive_seconds,full_circuit_correction_seconds,measurement_sd,measurement_count,guarded_cost_seconds\n";
    for(size_t i=0;i<c.size();++i) {const auto& x=c[i];const auto& n=x.counts;
      f<<std::setprecision(17)<<x.mode<<','<<x.groupSize<<','<<x.groups<<','<<x.seconds<<','<<x.requiredMiB<<','<<x.feasible<<','<<(i==selected)
       <<','<<n.inverseEvaluations<<','<<n.normalizationMults<<','<<n.weightedFeatureMults<<','<<n.rotations<<','<<n.plaintextMults<<','<<n.additions<<','<<n.paddingAdditions<<','<<n.centroidBootstraps
       <<','<<x.primitiveSeconds<<','<<x.seconds-x.primitiveSeconds<<','<<x.sd<<','<<x.measurements
       <<','<<x.seconds+(x.measurements?2.776*x.sd/std::sqrt(double(x.measurements)):0)<<'\n';}
    f.flush();if(!f)throw std::runtime_error("Failed writing layout candidates.");
}
} // namespace ckks_cluster
