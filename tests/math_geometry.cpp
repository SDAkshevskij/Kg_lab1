#include "geometry.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace math;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void close(float a,float b) { require(std::abs(a-b)<0.0001f,"Unexpected numeric result"); }
Vec4 transform(const Mat4& m,Vec4 v) {
    Vec4 out{};
    const float in[]={v.x,v.y,v.z,v.w};
    float result[4]{};
    for (int r=0;r<4;++r) for(int c=0;c<4;++c) result[r]+=m.at(r,c)*in[c];
    out={result[0],result[1],result[2],result[3]};
    return out;
}
int main() {
    try {
        auto cube=geometry::makeCube();
        for (const auto& v:cube.vertices) {
            close(dot(v.normal,v.normal),1);
            close(dot(v.normal,v.position),1);
            require(v.color.x>=0.25f && v.color.x<=1,"Color range");
        }
        for (size_t i=0;i<cube.indices.size();i+=3) {
            for (size_t j=i;j<i+3;++j) require(cube.indices[j]<cube.vertices.size(),"Invalid index");
            const auto& a=cube.vertices[cube.indices[i]];
            const auto& b=cube.vertices[cube.indices[i+1]];
            const auto& c=cube.vertices[cube.indices[i+2]];
            close(dot(cross(b.position-a.position,c.position-a.position),a.normal),4);
        }
        for (auto projection:{perspective(radians(60),2,0.1f,100),orthographic(8,2,0.1f,100)}) {
            auto near=transform(projection,{0,0,-0.1f,1}),far=transform(projection,{0,0,-100,1});
            close(near.z/near.w,0); close(far.z/far.w,1);
            require(projection.at(1,1)<0,"Vulkan Y direction");
        }
        Vec3 p{2,3,8}, angles{25,-40,15};
        Mat4 pose=translation(p.x,p.y,p.z)*rotationZ(radians(angles.z))*
                  rotationY(radians(angles.y))*rotationX(radians(angles.x));
        Mat4 product=cameraView(p,angles)*pose;
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) close(product.at(r,c),r==c?1:0);
        auto m=translation(3,4,5)*rotationZ(radians(90))*scaling(2,3,4);
        Vec4 transformed=transform(m,{1,0,0,1});
        close(transformed.x,3); close(transformed.y,6); close(transformed.z,5);
        for(float pitch:{-89.0f,0.0f,89.0f}) for(float yaw:{-180.0f,0.0f,180.0f})
            close(dot(direction(pitch,yaw),direction(pitch,yaw)),1);
        std::cout<<"PASS: cube geometry/normals, camera inverse, Vulkan projections, transforms, light directions\n";
    } catch(const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
}
