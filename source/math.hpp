#pragma once

#include <cmath>
#include <numbers>

namespace math {

struct Vec3 { float x{}, y{}, z{}; };
struct alignas(16) Vec4 { float x{}, y{}, z{}, w{}; };
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
inline Vec3 normalized(Vec3 v) {
    float length = std::sqrt(dot(v,v));
    return length > 0.000001f ? v * (1.0f/length) : Vec3{};
}
inline Vec4 vec4(Vec3 v, float w = 0) { return {v.x,v.y,v.z,w}; }


constexpr float radians(float degrees) {
    return degrees * std::numbers::pi_v<float> / 180.0f;
}


struct Mat4 {
    float v[16]{};
    float& at(int row, int col) { return v[col * 4 + row]; }
    float at(int row, int col) const { return v[col * 4 + row]; }
};

inline Mat4 identity() {
    Mat4 m;
    for (int i = 0; i < 4; ++i) m.at(i, i) = 1.0f;
    return m;
}

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 m;
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            for (int k = 0; k < 4; ++k)
                m.at(row, col) += a.at(row, k) * b.at(k, col);
    return m;
}

inline Mat4 translation(float x, float y, float z) {
    Mat4 m = identity();
    m.at(0, 3) = x; m.at(1, 3) = y; m.at(2, 3) = z;
    return m;
}

inline Mat4 scaling(float x, float y, float z) {
    Mat4 m = identity();
    m.at(0, 0) = x; m.at(1, 1) = y; m.at(2, 2) = z;
    return m;
}

inline Mat4 rotationX(float angle) {
    Mat4 m = identity();
    float c = std::cos(angle), s = std::sin(angle);
    m.at(1, 1) = c; m.at(1, 2) = -s;
    m.at(2, 1) = s; m.at(2, 2) = c;
    return m;
}

inline Mat4 rotationY(float angle) {
    Mat4 m = identity();
    float c = std::cos(angle), s = std::sin(angle);
    m.at(0, 0) = c; m.at(0, 2) = s;
    m.at(2, 0) = -s; m.at(2, 2) = c;
    return m;
}

inline Mat4 rotationZ(float angle) {
    Mat4 m = identity();
    float c = std::cos(angle), s = std::sin(angle);
    m.at(0, 0) = c; m.at(0, 1) = -s;
    m.at(1, 0) = s; m.at(1, 1) = c;
    return m;
}



inline Mat4 perspective(float fov, float aspect, float near, float far) {
    Mat4 m;
    float f = 1.0f / std::tan(fov / 2.0f);
    m.at(0, 0) = f / aspect;
    m.at(1, 1) = -f;
    m.at(2, 2) = far / (near - far);
    m.at(2, 3) = far * near / (near - far);
    m.at(3, 2) = -1.0f;
    return m;
}

inline Mat4 orthographic(float height, float aspect, float near, float far) {
    Mat4 m = identity();
    m.at(0, 0) = 2.0f / (height * aspect);
    m.at(1, 1) = -2.0f / height;
    m.at(2, 2) = 1.0f / (near - far);
    m.at(2, 3) = near / (near - far);
    return m;
}


inline Vec3 direction(float pitch, float yaw) {
    float p = radians(pitch), y = radians(yaw);
    return {std::cos(p)*std::sin(y), std::sin(p), -std::cos(p)*std::cos(y)};
}


inline Mat4 cameraView(Vec3 position, Vec3 degrees) {
    return rotationX(-radians(degrees.x)) * rotationY(-radians(degrees.y)) *
           rotationZ(-radians(degrees.z)) * translation(-position.x,-position.y,-position.z);
}

inline Mat4 lookAt(Vec3 eye, Vec3 target) {
    const Vec3 forward = normalized(target - eye);
    const Vec3 up = std::abs(forward.y) > 0.99f ? Vec3{1,0,0} : Vec3{0,1,0};
    const Vec3 right = normalized(cross(forward, up));
    const Vec3 axes[] = {right, cross(right, forward), forward * -1.0f};
    Mat4 view = identity();
    for (int i = 0; i < 3; ++i) {
        view.at(i, 0) = axes[i].x;
        view.at(i, 1) = axes[i].y;
        view.at(i, 2) = axes[i].z;
        view.at(i, 3) = -dot(axes[i], eye);
    }
    return view;
}

}
