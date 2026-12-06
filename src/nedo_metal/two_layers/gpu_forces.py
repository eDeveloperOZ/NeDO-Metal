"""Device-resident NeDO gradient including moving body, cloth contact and elasticity."""

from pathlib import Path
import mlx.core as mx

from .elastic_metal import ElasticGradient, _GEOMETRY

_HEADER = Path(__file__).with_name("gpu_forces.metal").read_text()

_ANGLE_HEADER = (
    Path(__file__).with_name("hinge_precision.metal").read_text()
    + Path(__file__).with_name("hinge_angle.metal").read_text()
)

_DEVICE_ELASTIC = mx.fast.metal_kernel(
    name="nedo_device_elastic_gradient",
    input_names=["x", "faces", "hinges", "dm", "area", "weights"],
    output_names=["terms"],
    header=_GEOMETRY + _ANGLE_HEADER,
    source="#define NEDO_DEVICE_ANGLE\n"
    + Path(__file__).with_name("elastic.metal").read_text(),
)


_VERTEX = mx.fast.metal_kernel(
    name="nedo_vertex_body_gradient",
    input_names=["x", "inertial", "prev", "points", "motion", "normals", "mass"],
    output_names=["gradient"],
    header=_HEADER,
    source="""
    #pragma clang fp contract(off)
    int i=thread_position_in_grid.x;
    if (i>=mass_shape[0]) return;
    auto load=[&](auto array){ return float3(array[3*i],array[3*i+1],array[3*i+2]); };
    float3 p=load(x), norm=load(normals);
    constexpr float dt=1.f/300.f;
    float3 g=mass[i]*(p-load(inertial))/(dt*dt);
    g.y += 9.81f*mass[i];
    float penetration=max(0.005f-force_dot(p-load(points),norm),0.f);
    float force=2000.f*(penetration/0.005f)*penetration;
    if (force>0) {
        float3 slip=friction_gradient(p-load(prev)-load(motion),norm,0.7f*force);
        g+=(-force*norm + slip);
    }
    gradient[3*i]=g.x;gradient[3*i+1]=g.y;gradient[3*i+2]=g.z;
    """,
)

_PAIRS = mx.fast.metal_kernel(
    name="nedo_active_contact_terms",
    input_names=["x", "prev", "faces", "edges", "vt_a", "vt_b", "ee_a", "ee_b"],
    output_names=["head", "links", "term"],
    header=_HEADER,
    atomic_outputs=True,
    source="""
    #pragma clang fp contract(off)
    int row=thread_position_in_grid.x;
    if(row>=vt_a_shape[0]+ee_a_shape[0]) return;
    int4 ids;
    bool vt=row<vt_a_shape[0];
    if(vt) {
        int f=vt_b[row];
        ids=int4(vt_a[row],faces[3*f],faces[3*f+1],faces[3*f+2]);
    }else{
        int k=row-vt_a_shape[0],e=ee_a[k],f=ee_b[k];
        ids=int4(edges[2*e],edges[2*e+1],edges[2*f],edges[2*f+1]);
    }
    auto at=[&](int i){ return float3(x[3*i],x[3*i+1],x[3*i+2]); };
    float3 a=at(ids.x),b=at(ids.y),c=at(ids.z),d=at(ids.w);
    float3 alo=vt?a:min(a,b), ahi=vt?a:max(a,b);
    float3 blo=vt?min(b,min(c,d)):min(c,d), bhi=vt?max(b,max(c,d)):max(c,d);
    if(!contact_boxes_overlap(alo,ahi,blo,bhi,0.002f)) return;
    float3 separation; float4 weights;
    if(vt){
        float3 bary;
        separation=a-nearest_face(a,b,c,d,bary);
        weights=float4(1,-bary.x,-bary.y,-bary.z);
    }else{
        float2 st=edge_coordinates(a,b,c,d);
        separation=(a+st.x*(b-a))-(c+st.y*(d-c));
        weights=float4(1-st.x,st.x,st.y-1,-st.y);
    }
    float distance=precise::sqrt(force_dot(separation,separation));
    if(!(distance>0 && distance<0.002f)) return;
    float penetration=0.002f-distance,force=1000.f*(penetration/0.002f)*penetration;
    float3 normal=separation/distance, relative=0;
    for(int i=0;i<4;++i){
        int v=ids[i];
        relative+=weights[i]*(at(v)-float3(prev[3*v],prev[3*v+1],prev[3*v+2]));
    }
    float3 gradient=-force*normal + friction_gradient(relative,normal,0.8f*force);
    for(int i=0;i<3;++i) atomic_store_explicit(&term[7*row+i],as_type<int>(gradient[i]),memory_order_relaxed);
    for(int i=0;i<4;++i){
        int node=4*row+i;
        atomic_store_explicit(&term[7*row+3+i],as_type<int>(weights[i]),memory_order_relaxed);
        int old=atomic_exchange_explicit(&head[ids[i]],node+1,memory_order_relaxed);
        atomic_store_explicit(&links[node],old,memory_order_relaxed);
    }
    """,
)

_ACCUMULATE = mx.fast.metal_kernel(
    name="nedo_accumulate_contacts",
    input_names=["base", "head", "links", "term"],
    output_names=["gradient"],
    source="""
    #pragma clang fp contract(off)
    int i=thread_position_in_grid.x;
    if(i>=base_shape[0]) return;
    float3 total(base[3*i],base[3*i+1],base[3*i+2]);
    auto accumulate=[&](int n){
        int row=n/4,corner=n%4;
        float3 f(as_type<float>(term[7*row]),as_type<float>(term[7*row+1]),as_type<float>(term[7*row+2]));
        total+=as_type<float>(term[7*row+3+corner])*f;
    };
    // Atomic insertion order varies. Sort incident pairs by reference row
    // before summing and handle any valence without discarding contributions.
    int ordered[16], count=0, next=head[i];
    while(next && count<16){
        int n=next-1,j=count;
        while(j>0 && ordered[j-1]>n){ordered[j]=ordered[j-1];--j;}
        ordered[j]=n; ++count; next=links[n];
    }
    if (!next) {
        for(int j=0;j<count;++j) accumulate(ordered[j]);
    } else {
        int last=-1;
        while(true){
            int smallest=0x7fffffff;
            for(int p=head[i];p;p=links[p-1]) if (p-1>last) smallest=min(smallest,p-1);
            if(smallest==0x7fffffff) break;
            accumulate(smallest);last=smallest;
        }
    }
    gradient[3*i]=total.x;gradient[3*i+1]=total.y;gradient[3*i+2]=total.z;
    """,
)


class DeviceForces:
    def __init__(self, scene, edges, hinges, w, dm, area, mass):
        self.elastic = ElasticGradient(scene.faces, hinges, dm, area, w, len(mass))
        self.edges = mx.array(edges)
        self.mass = mx.array(mass)

    def evaluate(self, x, inertial, previous, planes, vt, ee):
        elastic = self.elastic
        base = _VERTEX(
            inputs=[x, inertial, previous, *planes, self.mass],
            grid=(elastic.n, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(elastic.n, 3)],
            output_dtypes=[mx.float32],
        )[0]
        terms = _DEVICE_ELASTIC(
            inputs=[x, *elastic.inputs],
            grid=(elastic.rows, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(elastic.rows, 7, 3)],
            output_dtypes=[mx.float32],
        )[0]
        base = elastic.add(base, terms)
        rows = len(vt[0]) + len(ee[0])
        if not rows:
            return base
        head, links, contact = _PAIRS(
            inputs=[x, previous, elastic.inputs[0], self.edges, *vt, *ee],
            grid=(rows, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(elastic.n,), (rows * 4,), (rows * 7,)],
            output_dtypes=[mx.int32] * 3,
            init_value=0,
        )
        return _ACCUMULATE(
            inputs=[base, head, links, contact],
            grid=(elastic.n, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(elastic.n, 3)],
            output_dtypes=[mx.float32],
        )[0]
