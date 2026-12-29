#pragma once
// Bootstrap covariance wire order. Use only the BSD-licensed MTK operations.
// SO(3) right increments, gravity on the 9.809 sphere, chart axis 1.
#include <IKFoM_toolkit/mtk/types/vect.hpp>
#include <IKFoM_toolkit/mtk/types/SOn.hpp>
#include <IKFoM_toolkit/mtk/types/S2.hpp>
#include <IKFoM_toolkit/mtk/build_manifold.hpp>
using Translation3 = MTK::vect<3, double>;
using SO3 = MTK::SO3<double>;
using S2 = MTK::S2<double, 98090, 10000, 1>;
MTK_BUILD_MANIFOLD(BootstrapTangent,
    ((Translation3, pos)) ((SO3, rot))
    ((SO3, offset_R_L_I)) ((Translation3, offset_T_L_I))
    ((Translation3, vel)) ((Translation3, bg)) ((Translation3, ba))
    ((S2, grav))
);
static_assert(BootstrapTangent::DOF == 23, "Unexpected filter tangent dimension");
