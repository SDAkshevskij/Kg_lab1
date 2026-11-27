#pragma once
#include "math.hpp"
#include <array>
#include <cstdint>

namespace geometry {
struct Vertex {
    math::Vec3 position, normal, color;
    std::array<float,2> uv;
};
struct Cube {
    std::array<Vertex,24> vertices;
    std::array<uint16_t,36> indices;
};

inline Cube makeCube() {
    using namespace math;
    const Vec3 corners[] = {{-1,-1,-1},{1,-1,-1},{-1,1,-1},{1,1,-1},
                            {-1,-1,1},{1,-1,1},{-1,1,1},{1,1,1}};

    const int faces[6][4] = {{0,2,3,1},{4,5,7,6},{0,4,6,2},
                             {1,3,7,5},{0,1,5,4},{2,6,7,3}};
    const std::array<float,2> uv[] = {{0,1},{1,1},{1,0},{0,0}};
    Cube cube{};
    for (int face=0; face<6; ++face) {
        Vec3 a=corners[faces[face][0]], b=corners[faces[face][1]], c=corners[faces[face][2]];
        Vec3 normal = normalized(cross(b-a,c-a));
        for (int j=0; j<4; ++j) {
            Vec3 p=corners[faces[face][j]];
            Vertex& vertex = cube.vertices[face*4+j];
            vertex.position = p;
            vertex.normal = normal;
            vertex.uv = uv[j];
            vertex.color = {0.25f+0.375f*(p.x+1),
                            0.25f+0.375f*(p.y+1),
                            0.25f+0.375f*(p.z+1)};
        }
        const int local[] = {0,1,2,0,2,3};
        for (int j=0; j<6; ++j) cube.indices[face*6+j]=uint16_t(face*4+local[j]);
    }
    return cube;
}
}
