// Packed coordinates are tightly spaced in the MLX arrays.
#define DAT_VEC(buf, i) float3(buf[3*(i)], buf[3*(i)+1], buf[3*(i)+2])
inline float dat_max(float3 value) { return max(value.x, max(value.y, value.z)); }
