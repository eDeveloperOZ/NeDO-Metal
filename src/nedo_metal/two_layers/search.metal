// Squared VT and EE distance filters from the released NeDO broad phase.
inline float sq(float3 u) { return dot(u,u); }
inline float seg_sq(float3 p, float3 a, float3 b) {
    float3 d=b-a;
    float t=clamp(dot(p-a,d)/max(sq(d),1.e-30f),0.f,1.f);
    return sq(p-a-t*d);
}
inline float tri_sq(float3 p,float3 a,float3 b,float3 c) {
    float3 u=b-a,v=c-a,n=cross(u,v),r=p-a;
    float d=sq(n);
    if(d>0.f) {
        float s=dot(cross(r,v),n)/d,t=dot(cross(u,r),n)/d;
        if(s>=0.f && t>=0.f && s+t<=1.f) return sq(r-s*u-t*v);
    }
    return min(seg_sq(p,a,b),min(seg_sq(p,b,c),seg_sq(p,c,a)));
}
inline float diff_prod(float a,float b,float c,float d) {
    float cd=c*d; return fma(a,b,-cd)+fma(-c,d,cd);
}
inline float edge_sq(float3 p,float3 q,float3 c,float3 d) {
    float3 u=q-p,v=d-c,r=p-c;
    float a=sq(u),e=sq(v),b=dot(u,v),f=dot(v,r),g=dot(u,r);
    float det=diff_prod(a,e,b,b);
    float s=det>0.f?clamp(diff_prod(b,f,g,e)/det,0.f,1.f):0.f;
    float t=(b*s+f)/max(e,1.e-30f);
    if(t<0.f) s=clamp(-g/max(a,1.e-30f),0.f,1.f);
    if(t>1.f) s=clamp((b-g)/max(a,1.e-30f),0.f,1.f);
    t=clamp(t,0.f,1.f);
    if(e<=1.e-5f) s=clamp(-g/max(a,1.e-30f),0.f,1.f);
    if(a<=1.e-5f) { s=0.f; t=clamp(f/max(e,1.e-30f),0.f,1.f); }
    if(e<=1.e-5f) t=0.f;
    return sq(r+s*u-t*v);
}
inline float3 at3(device const float *v,int i) { return float3(v[3*i],v[3*i+1],v[3*i+2]); }
