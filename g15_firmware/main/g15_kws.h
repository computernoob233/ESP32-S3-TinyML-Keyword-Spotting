#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "g15_kws_tables.h"
#include "g15_kws_weights.h"

namespace g15kws {
inline constexpr const char* labels[]={"yes","no","go","stop","up","down","left","right"};
struct Prediction { int label=-1; float probability=0; };
// Streaming MFCCs, 25 ms analysis window, 10 ms hop, 98 frames per decision.
class Recognizer {
public:
    void Reset() {
        cursor_=filled_=frames_=next_=hop_=0;
        previous_=0;
    }
    bool Push(float filtered) {
        samples_[cursor_]=filtered-.97f*previous_;
        previous_=filtered;
        cursor_=(cursor_+1)%400;
        if (filled_<400) {
            if (++filled_<400) return false;
        } else if (++hop_<160) return false;
        hop_=0;
        Frame();
        next_=(next_+1)%98;
        ++frames_;
        return frames_>=98 && (frames_-98)%10==0;
    }
    Prediction Predict() const {
        float peak=0, sum=0, centroid=0, minimum=1e10f;
        for(float e:energy_) { peak=std::max(peak,e);minimum=std::min(minimum,e); }
        for(int i=0;i<98;++i){
            float v=std::max(0.f,energy_[(next_+i)%98]-.04f*peak);
            sum+=v;centroid+=i*v;
        }
        const int center=int(.5f+centroid/std::max(1e-20f,sum));
        float pooled[156], means[13]={};
        int8_t input[156];
        for(int t=0;t<12;++t){
            float pool[13]={};
            for(int k=0;k<6;++k){
                int j=std::clamp(center-36+t*6+k,0,97);
                const float* row=mfcc_[(next_+j)%98];
                for(int c=0;c<13;++c) pool[c]+=row[c];
            }
            for(int c=0;c<13;++c){
                int i=t*13+c;
                pooled[i]=pool[c]/6; means[c]+=pooled[i]/12;
            }
        }
        for(int i=0;i<156;++i){
            int c=i%13;
            float z=(pooled[i]-means[c]*(c==0?1.f:.65f)-mu[i])*inv_sd[i];
            input[i]=int8_t(std::nearbyint(std::clamp(z,-4.f,4.f)/scales[0]));
        }
        int8_t hidden[96];
        for(int j=0;j<96;++j){
            int32_t accum=0;
            for(int i=0;i<156;++i) accum+=input[i]*w1[j*156+i];
            hidden[j]=int8_t(std::nearbyint(std::clamp((accum*scales[1]+bias1[j])/scales[2],0.f,127.f)));
        }
        float scores[8]; int best=0;
        for(int j=0;j<8;++j){
            int32_t accum=0;
            for(int i=0;i<96;++i) accum+=hidden[i]*w2[j*96+i];
            scores[j]=accum*scales[3]+bias2[j];
            if(scores[j]>scores[best]) best=j;
        }
        float denom=0;
        for(float v:scores) denom+=std::exp(v-scores[best]);
        float prob=1.f/denom;
        if(peak<1e-7f || peak<2.8f*minimum || prob<.75f) return {-1,prob};
        return {best,prob};
    }
private:
    void Frame(){
        float e=0;
        for(int i=0;i<512;++i){
            float s=i<400?samples_[(cursor_+i)%400]:0.f;
            real_[i]=i<400?s*window[i]:0.f; imag_[i]=0;e+=s*s;
        }
        energy_[next_]=e/400;
        for(int i=1,j=0;i<512;++i){
            int bit=256;
            while(j&bit){j^=bit;bit>>=1;}
            j^=bit;
            if(i<j) std::swap(real_[i],real_[j]);
        }
        for(int len=2;len<=512;len*=2){
            for(int i=0;i<512;i+=len){
                for(int j=0;j<len/2;++j){
                    int a=i+j,b=a+len/2,k=j*(512/len);
                    float r=real_[b]*cosine[k]-imag_[b]*sine[k];
                    float s=real_[b]*sine[k]+imag_[b]*cosine[k];
                    real_[b]=real_[a]-r;imag_[b]=imag_[a]-s;
                    real_[a]+=r;imag_[a]+=s;
                }
            }
        }
        float mel[41]={};
        for(int i=0;i<=256;++i){
            float p=(real_[i]*real_[i]+imag_[i]*imag_[i])/512;
            int k=mel_index[i];mel[k]+=p*mel1[i];mel[k+1]+=p*mel2[i];
        }
        for(int k=0;k<40;++k) mel[k]=std::log(std::max(1e-10f,mel[k]));
        for(int c=0;c<13;++c){
            float value=0;
            for(int k=0;k<40;++k)value+=mel[k]*dct_weights[c*40+k];
            mfcc_[next_][c]=value;
        }
    }
    float real_[512]{},imag_[512]{},samples_[400]{},mfcc_[98][13]{},energy_[98]{},previous_=0;
    int cursor_=0,filled_=0,next_=0,hop_=0;
    uint32_t frames_=0;
};
}
