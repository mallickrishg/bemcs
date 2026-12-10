import os
import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import bemcs
from . import bemcs as _core
import pandas as pd
import matplotlib.pyplot as plt

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # numba is optional; only use_numba=True needs it
    NUMBA_AVAILABLE = False
    prange = range

    def njit(*args, **kwargs):
        """Stand-in for numba.njit: returns the function itself, with .py_func."""

        def wrap(fn):
            fn.py_func = fn
            return fn

        if len(args) == 1 and callable(args[0]) and not kwargs:
            return wrap(args[0])
        return wrap


# Slip gradient functions
# =============================================================================
# Plane-strain element kernels: scalar formulas shared by numpy and numba drivers
#
# _quadratic_slip_f and _linear_force_g were generated with sympy from the
# original closed forms (bemcs.quadratic_kernel_farfield and the inner closures
# of get_displacement_stress_kernel_force_planestrain) by common-subexpression
# elimination, with every (a -/+ x)^2 + y^2 evaluated in that factored form
# (inside logs and denominators) rather than as the expanded polynomial.
# _quadratic_slip_f is in addition expanded about the element endpoint nearest
# the observation point (x = s a + xi), so the small quantities near a node
# (xi, y) are never formed as differences of large numbers: it is accurate to
# ~1e-15 relative down to at least 1e-8 a from a node (notes/tasks.md issue 16).
# The force formulas were already well conditioned near endpoints and are kept
# in their original variables. Both work on scalars (numba drivers) and on
# numpy arrays (numpy drivers, through .py_func).
#
# These generated formulas are now the source of truth. The original closed
# forms they were generated from (bemcs.quadratic_kernel_farfield,
# f_slip_to_displacement_stress, the force-kernel closures, and the antiplane
# slip/force kernels) were removed from the package; they are in the git history
# at commit 0ca988d (bemcs/bemcs.py and bemcs/bemAssembly.py of an earlier
# commit, e.g. c078cbc, for the numba force kernels).
# =============================================================================

@njit(cache=True, error_model="numpy")
def _quadratic_slip_f(xi, y, a, nu, s, f):
    """Fill f (7, 3) with f0..f6 for the 3 quadratic shape functions.

        The observation point is given relative to the element endpoint x = s a (s = +1 or -1):
        local x = s a + xi. Every polynomial is expanded about that endpoint, so evaluate with the
        endpoint nearest the point. Generated with sympy from bemcs.quadratic_kernel_farfield."""
    am = (1 - s) * a - xi  # a - x, exact near the endpoint x = s a
    ap = (1 + s) * a + xi  # a + x
    Am = np.pi / 2 * np.sign(y / am) - np.arctan(y / am)
    Ap = np.pi / 2 * np.sign(y / ap) - np.arctan(y / ap)
    Rm = am**2 + y**2
    Rp = ap**2 + y**2
    Lm = np.log(Rm)
    Lp = np.log(Rp)
    x0 = 0.1875*xi
    x1 = 0.1875*s
    x2 = a*x1
    x3 = 1/a
    x4 = 0.046875*x3
    x5 = xi**2
    x6 = Lm*x5
    x7 = x4*x6
    x8 = y**2
    x9 = x4*x8
    x10 = Lp*x9
    x11 = s*xi
    x12 = 0.09375*x11
    x13 = Lm*x12
    x14 = Lm*x9
    x15 = Lp*x5
    x16 = x15*x4
    x17 = Lp*x12
    x18 = Am*x1
    x19 = x18*y
    x20 = Ap*x1
    x21 = x20*y
    x22 = x3*y
    x23 = x0*x22
    x24 = Am*x23
    x25 = Ap*x23
    x26 = 0.046875*a
    x27 = Lm*x26
    x28 = Lp*x26
    x29 = 0.1875*x3
    x30 = x29*x8
    x31 = 0.140625*Lp
    x32 = x31*xi
    x33 = 0.28125*Am
    x34 = x33*y
    x35 = 0.28125*Ap
    x36 = x35*y
    x37 = 0.375*x11
    x38 = 0.140625*Lm
    x39 = x38*xi
    x40 = xi**3
    x41 = a**2
    x42 = 1/x41
    x43 = x40*x42
    x44 = 0.046875*x43
    x45 = y**3
    x46 = x42*x45
    x47 = 0.09375*x46
    x48 = s*x8
    x49 = x3*x38
    x50 = x42*x8
    x51 = s*x5
    x52 = x3*x31
    x53 = x42*x5
    x54 = 0.5625*s
    x55 = x22*x54
    x56 = Am*x55
    x57 = Ap*x55
    x58 = -Am*x47 - Ap*x47 - Lm*x44 + Lp*x44 - 0.0625*a - s*x27 + s*x28 + x27 + x28 - x29*x5 + x30 - x32*x50 + x32 + x34*x53 + x34 + x36*x53 + x36 - x37 + x39*x50 - x39 + x48*x49 - x48*x52 - x49*x51 + x51*x52 + x56*xi + x57*xi
    x59 = 1/(np.pi*(nu - 1))
    x60 = 0.375*x3
    x61 = 0.15625*Lp
    x62 = 0.3125*Am
    x63 = 0.3125*Ap
    x64 = 0.28125*x3
    x65 = x8*xi
    x66 = 0.28125*x42
    x67 = Lm*x66
    x68 = x5*y
    x69 = 0.5625*x42
    x70 = Am*x69
    x71 = Ap*x69
    x72 = 1.125*s
    x73 = x22*x72
    x74 = Am*x73
    x75 = Ap*x73
    x76 = 0.09375*x22
    x77 = Lp*x76
    x78 = Lm*x76
    x79 = x0*x3
    x80 = Am*x79
    x81 = Ap*x79
    x82 = Lm*x22
    x83 = 0.28125*s
    x84 = xi*y
    x85 = x3*xi
    x86 = x54*x85
    x87 = Lp*x22
    x88 = Lp*x66
    x89 = Am*x86 + Ap*x86 + 0.5625*x22 - x33*x50 + x33*x53 + x33 - x35*x50 + x35*x53 + x35 + x67*x84 + x82*x83 - x83*x87 - x84*x88
    x90 = 0.5625*x53
    x91 = Lm*x69
    x92 = x72*x85
    x93 = 0.09375*s
    x94 = Lm*x93
    x95 = Lp*x93
    x96 = 0.09375*x85
    x97 = Lm*x96
    x98 = Lp*x96
    x99 = x29*y
    x100 = Am*x99
    x101 = Ap*x99
    x102 = x11*x64
    x103 = -Lm*x102 + Lp*x102 - x31*x50 + x31*x53 + x31 + x38*x50 - x38*x53 - x38 - x54 + x56 + x57 + x70*x84 + x71*x84 - 0.5625*x85
    x104 = 1.125*y
    x105 = x104*x42
    x106 = x105*xi
    x107 = 0.375*x45
    x108 = 0.375*x68
    x109 = 0.75*x41
    x110 = x109*y
    x111 = xi**4
    x112 = Am*x29
    x113 = x111*x112
    x114 = y**4
    x115 = x112*x114
    x116 = Ap*x29
    x117 = x111*x116
    x118 = x114*x116
    x119 = a*x5
    x120 = 0.75*Am
    x121 = x119*x120
    x122 = a*x8
    x123 = x120*x122
    x124 = s*x40
    x125 = x120*x124
    x126 = 0.75*Ap
    x127 = x119*x126
    x128 = x122*x126
    x129 = x124*x126
    x130 = 0.75*x11
    x131 = a*y
    x132 = x130*x131
    x133 = x5*x60
    x134 = Am*x8
    x135 = x133*x134
    x136 = Ap*x8
    x137 = x133*x136
    x138 = x130*x134
    x139 = x130*x136
    x140 = 1.125*x45
    x141 = Lm*x140
    x142 = 4.5*x40
    x143 = Am*x142
    x144 = Ap*x142
    x145 = y**5
    x146 = x145*x66
    x147 = xi**5
    x148 = Am*x147
    x149 = Ap*x147
    x150 = 1.125*x68
    x151 = 4.5*x65
    x152 = a*xi
    x153 = x41*y
    x154 = Lm*x111
    x155 = x66*y
    x156 = Am*x114
    x157 = x3*x54
    x158 = x114*xi
    x159 = Ap*x114
    x160 = 0.5625*x46
    x161 = 1.125*x43
    x162 = 2.25*s
    x163 = Am*x162
    x164 = Ap*x162
    x165 = Am*x111
    x166 = s*x3
    x167 = 2.8125*x166
    x168 = Ap*x111
    x169 = Lp*x111
    x170 = x45*x92
    x171 = x40*x72
    x172 = 3.375*x3
    x173 = x5*x8
    x174 = s*x173
    x175 = x172*x174
    x176 = Am*x151 + Am*x175 + Ap*x151 + Ap*x175 + Lm*x146 + Lm*x150 + Lm*x170 - Lp*x140 - Lp*x146 - Lp*x150 - Lp*x170 - x104*x152 + x119*x163 + x119*x164 + x122*x163 + x122*x164 + x134*x161 + x136*x161 + x141 + x143 + x144 + x148*x69 + x149*x69 - x15*x160 - x153*x72 + x154*x155 - x155*x169 + x156*x157 + x157*x159 + x158*x70 + x158*x71 + x160*x6 + x165*x167 + x167*x168 + x171*x82 - x171*x87
    x177 = x59/(Rm*Rp)
    x178 = 2.25*x45
    x179 = Lm*x178
    x180 = 9.0*x40
    x181 = x145*x69
    x182 = 1.125*x42
    x183 = 2.25*x68
    x184 = 9.0*x65
    x185 = x3*x72
    x186 = Am*x182
    x187 = Ap*x182
    x188 = 2.25*x40
    x189 = x188*x50
    x190 = 4.5*s
    x191 = Am*x190
    x192 = Ap*x190
    x193 = 5.625*x166
    x194 = x11*x3
    x195 = Lm*x188
    x196 = s*x22
    x197 = 6.75*x3
    x198 = x174*x197
    x199 = 0.375*x40
    x200 = 0.375*x65
    x201 = x109*xi
    x202 = 0.09375*x3
    x203 = x154*x202
    x204 = x114*x202
    x205 = Lm*x204
    x206 = 0.375*Lm
    x207 = x119*x206
    x208 = x122*x206
    x209 = s*x199
    x210 = Lm*x209
    x211 = 0.375*x122
    x212 = s*x211
    x213 = x119*x72
    x214 = x169*x202
    x215 = Lp*x204
    x216 = Lp*x119
    x217 = 0.375*x216
    x218 = Lp*x211
    x219 = Lp*x209
    x220 = x30*x6
    x221 = x37*x8
    x222 = Lm*x221
    x223 = x15*x30
    x224 = Lp*x221
    x225 = Am*x178
    x226 = Ap*x178
    x227 = 1.125*x3
    x228 = x147*x66
    x229 = 2.25*x65
    x230 = x41*xi
    x231 = 2.25*x3
    x232 = x11*x8
    x233 = s*x114
    x234 = x233*x64
    x235 = x111*y
    x236 = Lp*x8
    x237 = 0.5625*x43
    x238 = x140*x53
    x239 = x122*x72
    x240 = 1.40625*x166
    x241 = x188*x196
    x242 = x15*x48
    x243 = 1.6875*x3
    x244 = Am*x181 + Am*x183 + Am*x238 + Am*x241 + Ap*x181 + Ap*x183 + Ap*x238 + Ap*x241 - Lm*x213 - Lm*x228 - Lm*x229 - Lm*x234 - Lm*x237*x8 - Lm*x239 + Lp*x188 + Lp*x213 + Lp*x228 + Lp*x229 + Lp*x234 + Lp*x239 - s*x142 - x111*x227 - x114*x227 - 5.0625*x119 - 3.9375*x122 - x154*x240 - x158*x67 + x158*x88 + x169*x240 - x173*x231 + x194*x225 + x194*x226 - x195 + x225 + x226 - x230*x72 - 4.5*x232 + x235*x70 + x235*x71 + x236*x237 + x242*x243 - x243*x48*x6
    x245 = 4.5*x45
    x246 = Am*x245
    x247 = Ap*x245
    x248 = x145*x182
    x249 = 4.5*x68
    x250 = Lp*x122
    x251 = x109*x111
    x252 = x109*x114
    x253 = a**4
    x254 = 3.0*x253
    x255 = x254*x5
    x256 = x254*x8
    x257 = a**3
    x258 = x257*x40
    x259 = 3.0*s
    x260 = x258*x259
    x261 = 4.5*x173*x41
    x262 = 9.0*x232*x257
    x263 = y**6
    x264 = xi**7
    x265 = 2.25*x263
    x266 = Lm*x265
    x267 = xi**6
    x268 = 6.75*x267
    x269 = s*x267
    x270 = a*x147
    x271 = xi**8
    x272 = y**8
    x273 = 4.5*x41
    x274 = x114*x273
    x275 = 4.5*x253
    x276 = x257*x65
    x277 = x114*x40
    x278 = x147*x8
    x279 = 11.25*x114
    x280 = x233*x41
    x281 = 15.75*x8
    x282 = x233*x5
    x283 = x114*x152
    x284 = 16.875*x111
    x285 = s*x41
    x286 = x122*x40
    x287 = x182*x263
    x288 = Lm*x50
    x289 = 1.125*x267
    x290 = x231*x264
    x291 = Lm*s
    x292 = 9.0*x270
    x293 = 9.0*x41
    x294 = x293*x8
    x295 = x114*x42
    x296 = 1.6875*x295
    x297 = x173*x285
    x298 = Lp*s
    x299 = Lm*x11
    x300 = x231*x263
    x301 = Lm*x114
    x302 = 9.0*x11
    x303 = a*x302
    x304 = 18.0*x124
    x305 = Lm*x122
    x306 = x124*x197
    x307 = x147*x48
    x308 = x197*x307
    x309 = Lp*x114
    x310 = Lm*x268 + Lm*x274 + Lm*x308 - Lp*x11*x300 - Lp*x265 - Lp*x268 - Lp*x274 - Lp*x289*x50 - Lp*x308 - x15*x279 - x15*x287 - x15*x294 + x154*x273 + x154*x281 + x154*x296 - x169*x273 - x169*x281 - x169*x296 + x172*x277 + x172*x278 + x227*x264 - x250*x304 + x263*x72 + 1.125*x263*x85 + x266 + 7.875*x269 + 19.125*x270 + x271*x67 - x271*x88 + x272*x67 - x272*x88 + x275*x48 - x275*x51 + 18.0*x276 + x279*x6 + 7.875*x280 + 10.125*x282 + 14.625*x283 + x284*x285 + x284*x48 + 33.75*x286 + x287*x6 + x288*x289 + x290*x291 - x290*x298 + x291*x292 - x292*x298 + x294*x6 + 33.75*x297 + x299*x300 + x301*x303 + x301*x306 - x303*x309 + x304*x305 - x306*x309
    x311 = x59/(Rm**2*Rp**2)
    x312 = 4.5*x263
    x313 = Lm*x312
    x314 = 13.5*x267
    x315 = x114*x293
    x316 = 22.5*x114
    x317 = 31.5*x8
    x318 = 2.25*x267
    x319 = x166*x264
    x320 = 4.5*x319
    x321 = 18.0*x270
    x322 = 18.0*x41
    x323 = 3.375*x295
    x324 = 18.0*a
    x325 = 13.5*x3
    x326 = x124*x325
    x327 = x257*x45
    x328 = x259*x327
    x329 = 3.0*x230*x45
    x330 = 3.0*x153*x40
    x331 = 6.0*x253*x84
    x332 = x257*x68
    x333 = 9.0*x332
    x334 = s*x333
    x335 = Am*x312
    x336 = Ap*x312
    x337 = y**7
    x338 = x111*x293
    x339 = x316*x5
    x340 = x111*x317
    x341 = x265*x53
    x342 = x318*x50
    x343 = x253*y
    x344 = s*x321
    x345 = x173*x322
    x346 = x11*x324
    x347 = 36.0*Am
    x348 = x122*x124
    x349 = 36.0*Ap
    x350 = x325*x48
    x351 = Am*x314 + Am*x315 + Am*x320 + Am*x338 + Am*x339 + Am*x340 + Am*x341 + Am*x342 + Am*x344 + Am*x345 + Ap*x314 + Ap*x315 + Ap*x320 + Ap*x338 + Ap*x339 + Ap*x340 + Ap*x341 + Ap*x342 + Ap*x344 + Ap*x345 - 12.375*a*x111*y - 7.875*a*x145 - 20.25*a*x45*x5 - 6.75*s*x145*xi - 6.75*s*x147*y - 4.5*s*x40*x41*y - 13.5*s*x40*x45 - 13.5*s*x41*x45*xi - 3.375*x111*x3*x45 - 3.375*x145*x3*x5 + x148*x350 + x149*x350 + x156*x326 + x156*x346 + x159*x326 + x159*x346 + x165*x323 + x168*x323 + x194*x335 + x194*x336 - 9.0*x257*x45 - 1.125*x267*x3*y + x271*x70 + x271*x71 + x272*x70 + x272*x71 - 1.125*x3*x337 + x302*x343 + x333 + x335 + x336 + x347*x348 + x348*x349
    x352 = 9.0*x263
    x353 = Am*x352
    x354 = Ap*x352
    x355 = 27.0*x267
    x356 = x114*x322
    x357 = 45.0*x5
    x358 = 63.0*x8
    x359 = 4.5*x267*x50
    x360 = 9.0*x319
    x361 = s*x270
    x362 = x173*x41
    x363 = 6.75*x295
    x364 = 36.0*a*x11
    x365 = 72.0*x348
    x366 = 27.0*x3
    x367 = x124*x366
    x368 = x366*x48
    f[0, 0] = x59*(x0 + x10 + x13 - x14 - x16 - x17 - x19 + x2 - x21 - x24 - x25 + x58 + x7)
    f[0, 1] = x59*(0.1875*Am*x42*x45 + 0.1875*Ap*x42*x45 - 0.03125*Lm*a*s + 0.03125*Lm*a + 0.28125*Lm*s*x3*x5 + 0.09375*Lm*x40*x42 - Lm*x48*x64 + 0.15625*Lm*xi + 0.03125*Lp*a*s + 0.03125*Lp*a + 0.28125*Lp*s*x3*x8 + 0.28125*Lp*x42*x8*xi - 0.09375*Lp*x43 + 0.125*a - s*x15*x64 + 0.75*s*xi + 0.375*x3*x5 - x60*x8 - x61*xi - x62*y - x63*y - x65*x67 - x68*x70 - x68*x71 - x74*xi - x75*xi)
    f[0, 2] = x59*(-x0 - x10 - x13 + x14 + x16 + x17 + x19 - x2 + x21 + x24 + x25 + x58 - x7)
    f[1, 0] = x59*(-x18 - x20 + x77 - x78 - x80 - x81 + x89)
    f[1, 1] = x59*(0.5625*Am*x42*x8 - Am*x90 - Am*x92 + 0.5625*Ap*x42*x8 - Ap*x90 - Ap*x92 + 0.5625*Lp*s*x3*y + 0.5625*Lp*x42*xi*y - 1.125*x22 - x54*x82 - x62 - x63 - x84*x91)
    f[1, 2] = x59*(x18 + x20 - x77 + x78 + x80 + x81 + x89)
    f[2, 0] = x59*(-x100 - x101 + x103 + x94 - x95 + x97 - x98 + 0.375)
    f[2, 1] = x59*(-Am*x106 - Ap*x106 + 0.5625*Lm*s*x3*xi + 0.28125*Lm*x42*x5 - 0.28125*Lm*x50 + 0.15625*Lm + 0.28125*Lp*x42*x8 - Lp*x86 + 1.125*s - x15*x66 + 1.125*x3*xi - x61 - x74 - x75)
    f[2, 2] = x59*(x100 + x101 + x103 - x94 + x95 - x97 + x98 - 0.375)
    f[3, 0] = x177*(x107 + x108 + x110 - x113 - x115 - x117 - x118 - x121 - x123 - x125 - x127 - x128 - x129 + x132 - x135 - x137 - x138 - x139 + x176)
    f[3, 1] = x177*(-Am*x180 - Am*x184 - Am*x189 - Am*x198 - Ap*x180 - Ap*x184 - Ap*x189 - Ap*x198 - Lm*x181 - Lm*x183 + 2.25*Lp*s*x3*x40*y + 2.25*Lp*s*x3*x45*xi + 0.5625*Lp*x111*x42*y + 0.5625*Lp*x145*x42 + 1.125*Lp*x42*x45*x5 + 2.25*Lp*x45 + 2.25*Lp*x5*y + 1.25*a*xi*y + 1.25*s*x41*y - x119*x191 - x119*x192 - x122*x191 - x122*x192 - x141*x53 - x148*x182 - x149*x182 - x154*x69*y - x156*x185 - x158*x186 - x158*x187 - x159*x185 - x165*x193 - x168*x193 - x179*x194 - x179 - x195*x196)
    f[3, 2] = x177*(-x107 - x108 - x110 + x113 + x115 + x117 + x118 + x121 + x123 + x125 + x127 + x128 + x129 - x132 + x135 + x137 + x138 + x139 + x176)
    f[4, 0] = x177*(x199 + x200 + x201 + x203 + x205 + x207 + x208 + x210 + x212 + x213 - x214 - x215 - x217 - x218 - x219 + x220 + x222 - x223 - x224 + x244)
    f[4, 1] = x177*(-Am*x248 - Am*x249 - Ap*x248 - Ap*x249 + 2.25*Lm*a*s*x5 + 2.25*Lm*a*s*x8 + 2.8125*Lm*s*x111*x3 + 0.5625*Lm*s*x114*x3 + 3.375*Lm*s*x3*x5*x8 + 0.5625*Lm*x114*x42*xi + 0.5625*Lm*x147*x42 + 1.125*Lm*x40*x42*x8 + 4.5*Lm*x40 + 4.5*Lm*x8*xi - Lp*x114*x157 - Lp*x142 - Lp*x147*x69 - Lp*x151 - Lp*x158*x69 + 9.625*a*x5 + 8.375*a*x8 + 9.0*s*x40 + 1.25*s*x41*xi + 9.0*s*x8*xi - x105*x165 - x105*x168 + 2.25*x111*x3 + 2.25*x114*x3 - x143*x196 - x144*x196 - x161*x236 - x162*x216 - x162*x250 - x167*x169 - x172*x242 - x194*x246 - x194*x247 - x225*x53 - x226*x53 - x246 - x247 + 4.5*x3*x5*x8)
    f[4, 2] = x177*(-x199 - x200 - x201 - x203 - x205 - x207 - x208 - x210 - x212 - x213 + x214 + x215 + x217 + x218 + x219 - x220 - x222 + x223 + x224 + x244)
    f[5, 0] = x311*(x251 + x252 + x255 - x256 + x260 - x261 - x262 + x310)
    f[5, 1] = x311*(-Lm*x307*x325 - Lm*x314 - Lm*x315 - Lm*x320 + 18.0*Lp*a*s*x114*xi + 18.0*Lp*a*s*x147 + 36.0*Lp*a*s*x40*x8 + 13.5*Lp*s*x114*x3*x40 + 13.5*Lp*s*x147*x3*x8 + 4.5*Lp*s*x263*x3*xi + 4.5*Lp*s*x264*x3 + 3.375*Lp*x111*x114*x42 + 9.0*Lp*x111*x41 + 31.5*Lp*x111*x8 + 9.0*Lp*x114*x41 + 22.5*Lp*x114*x5 + 2.25*Lp*x263*x42*x5 + 4.5*Lp*x263 + 2.25*Lp*x267*x42*x8 + 13.5*Lp*x267 + 0.5625*Lp*x271*x42 + 0.5625*Lp*x272*x42 + 18.0*Lp*x41*x5*x8 + 5.0*s*x253*x5 - s*x265 - 38.75*x111*x285 - 33.75*x111*x48 - x114*x299*x324 - 36.0*x124*x305 - x154*x293 - x154*x317 - x154*x323 - x194*x313 - x197*x277 - x197*x278 - 5.0*x253*x48 - 8.0*x258 - x265*x85 - x266*x53 - 15.75*x269 - 39.25*x270 - x271*x91 - x272*x91 - 28.0*x276 - 12.75*x280 - 20.25*x282 - 26.25*x283 - 65.5*x286 - x288*x318 - x290 - x291*x321 - 61.5*x297 - x301*x326 - x313 - x316*x6 - x322*x6*x8)
    f[5, 2] = x311*(-x251 - x252 - x255 + x256 - x260 + x261 + x262 + x310)
    f[6, 0] = x311*(-x328 - x329 + x330 + x331 + x334 - x351)
    f[6, 1] = x311*(Am*x355 + Am*x356 + Am*x359 + Am*x360 + Am*x365 + Ap*x355 + Ap*x356 + Ap*x359 + Ap*x360 + Ap*x365 - 14.75*a*x145 - 13.5*s*x147*y - 13.5*x11*x145 + 10.0*x11*x343 - 31.0*x11*x41*x45 - 27.75*x111*x131 - x111*x197*x45 - 42.5*x119*x45 - 21.0*x124*x153 - 27.0*x124*x45 - x145*x197*x5 + x148*x368 + x149*x368 + x156*x357 + x156*x364 + x156*x367 + x159*x357 + x159*x364 + x159*x367 + x165*x322 + x165*x358 + x165*x363 + x168*x322 + x168*x358 + x168*x363 + x186*x271 + x186*x272 + x187*x271 + x187*x272 + x194*x353 + x194*x354 - x22*x318 - x231*x337 - 18.0*x327 + 2.0*x332 + x335*x53 + x336*x53 + x347*x361 + x347*x362 + x349*x361 + x349*x362 + x353 + x354)
    f[6, 2] = x311*(x328 + x329 - x330 - x331 - x334 - x351)


@njit(cache=True, error_model="numpy")
def _linear_force_g(x, y, w, mu, nu, g):
    """Fill g (2 ramps, 2 force directions, 5 = [ux, uy, sxx, syy, sxy]) in the local
        frame at local (x, y). Generated from the closures of the old
        get_displacement_stress_kernel_force_planestrain (common subexpressions only)."""
    RFp = (w + x) ** 2 + y**2
    RFm = (w - x) ** 2 + y**2
    LFp = np.log(RFp)
    LFm = np.log(RFm)
    Tp = np.arctan((w + x) / y)
    Tm = np.arctan((w - x) / y)
    x0 = y**2
    x1 = 5*x0
    x2 = w + x
    x3 = x2**2
    x4 = 3*x3
    x5 = 4*nu
    x6 = -x4 + x5*(x2 - y)*(x2 + y)
    x7 = x0*(x5 - 5)
    x8 = -x
    x9 = w + x8
    x10 = 3*w
    x11 = x + x10
    x12 = x5 - 3
    x13 = x*x12
    x14 = nu - 1
    x15 = 8*w
    x16 = x14*x15
    x17 = LFm*x9
    x18 = Tm*x14
    x19 = x2*y
    x20 = 0.25*x19
    x21 = Tp*x14
    x22 = 1/mu
    x23 = 1/x14
    x24 = 1/np.pi
    x25 = 1/w
    x26 = x23*x24*x25
    x27 = x22*x26
    x28 = 4*w
    x29 = LFm - LFp
    x30 = x2*x29
    x31 = Tm + Tp
    x32 = 2*y
    x33 = x31*x32
    x34 = x27*y
    x35 = 0.03125*x34*(x28 + x30 - x33)
    x36 = -w*x5
    x37 = nu - 2
    x38 = x32*x37
    x39 = x9**2
    x40 = 4*x0
    x41 = 1/RFm
    x42 = 2*w
    x43 = x41*x42
    x44 = 2*nu
    x45 = x44 - 3
    x46 = 0.125*x26
    x47 = -nu*x15
    x48 = x44 - 1
    x49 = x30*x48
    x50 = 4*y
    x51 = 2*x0
    x52 = 0.0625*x26
    x53 = x29*x45
    x54 = x53*y
    x55 = x9*y
    x56 = x43*x55
    x57 = 2*x2
    x58 = x18*x57 + x21*x57
    x59 = x0*(x5 - 1)
    x60 = x12*x28
    x61 = 8*x19*x48
    x62 = x2*x44
    x63 = x29*y
    x64 = x63*(x44 + 1)
    x65 = -x56
    x66 = 0.5*x48*x63
    x67 = x44*y
    x68 = x2*(x10 + x8)
    x69 = -x5*(x0 + x68) + 3*x68
    x70 = LFm*x12*x39
    x71 = -LFp*x9 - 4*w + x17 + x33
    x72 = (1/32)*x34
    x73 = x37*x50
    x74 = -x44*(x0 + x3)
    x75 = 1/RFp
    x76 = x28*x75
    x77 = x42*x75
    x78 = x48*x9
    x79 = x29*x78
    x80 = 4*x9
    x81 = x19*x76
    x82 = x5*x9
    x83 = 2*x9
    x84 = x5*y
    g[0, 0, 0] = x27*(0.015625*LFm*(3*x11*x9 - x7) - 0.015625*LFp*(x1 + x6) - 0.0625*nu*x11*x17 + 0.0625*w*(x13 + x16) - x18*x20 - x20*x21)
    g[0, 0, 1] = x35
    g[0, 0, 2] = -x46*(Tm*x38 + Tp*x38 - 0.5*x30*x45 + x36 + x43*(3*x39 + x40))
    g[0, 0, 3] = x52*(x18*x50 + x21*x50 + x28*x41*(x39 + x51) + x47 - x49)
    g[0, 0, 4] = -x46*(0.5*x54 + x56 + x58)
    g[0, 1, 0] = x35
    g[0, 1, 1] = -0.015625*x27*(-LFm*(-3*w**2*x12 + 2*w*x*x12 + x**2*x12 - x59) + LFp*(x0 + x6) + Tm*x61 + Tp*x61 - x60*(x + x42))
    g[0, 1, 2] = x46*(Tm*x62 + Tp*x62 + 0.5*x64 + x65)
    g[0, 1, 3] = -x46*(x58 + x65 + x66)
    g[0, 1, 4] = -x46*(Tm*x67 + Tp*x67 + x36 + x39*x43 - 0.5*x49)
    g[1, 0, 0] = (1/64)*x22*x24*x25*(-x23*x70 + x23*(LFm*x7 + LFp*(x1 + x69) + x28*(-x13 + x16)) - 16*x31*x55)
    g[1, 0, 1] = x71*x72
    g[1, 0, 2] = x52*(Tm*x73 + Tp*x73 + x53*x9 + x76*(x4 + x40 + x74))
    g[1, 0, 3] = -x46*(x18*x32 + x21*x32 + x77*(x3 + x51 + x74) + 0.5*x79)
    g[1, 0, 4] = -x52*(x18*x80 + x21*x80 - x54 + x81)
    g[1, 1, 0] = x71*x72
    g[1, 1, 1] = (1/64)*x27*(LFm*x59 + LFp*(x0 + x69) - 8*x31*x78*y + x60*(x42 + x8) - x70)
    g[1, 1, 2] = x52*(Tm*x82 + Tp*x82 - x64 - x81)
    g[1, 1, 3] = -x46*(x18*x83 - x19*x77 + x21*x83 - x66)
    g[1, 1, 4] = x52*(Tm*x84 + Tp*x84 + x3*x76 + x47 + x79)


@njit(cache=True, error_model="numpy")
def _slip_local(f, node, y, mu, nu, cx, cy):
    """Local displacement and stress of quadratic node `node` for slip (cx, cy)
    along (t, n); generalization of Crouch & Starfield (sign as in
    bemcs.f_slip_to_displacement_stress)."""
    cx = -cx
    cy = -cy
    f1 = f[1, node]
    f2 = f[2, node]
    f3 = f[3, node]
    f4 = f[4, node]
    f5 = f[5, node]
    f6 = f[6, node]
    ux = cx * (2 * (1 - nu) * f1 - y * f4) + cy * (-(1 - 2 * nu) * f2 - y * f3)
    uy = cx * ((1 - 2 * nu) * f2 - y * f3) + cy * (2 * (1 - nu) * f1 + y * f4)
    sxx = 2 * mu * (cx * (2 * f3 + y * f5) + cy * (-f4 + y * f6))
    syy = 2 * mu * (cx * (-y * f5) + cy * (-f4 - y * f6))
    sxy = 2 * mu * (cx * (-f4 + y * f6) + cy * (-y * f5))
    return ux, uy, sxx, syy, sxy


@njit(cache=True, error_model="numpy")
def _to_global(R, ux, uy, sxx, syy, sxy):
    """Rotate a local displacement vector and stress tensor to global: u = R u', S = R S' R^T."""
    gx = R[0, 0] * ux + R[0, 1] * uy
    gy = R[1, 0] * ux + R[1, 1] * uy
    gxx = R[0, 0] ** 2 * sxx + 2 * R[0, 0] * R[0, 1] * sxy + R[0, 1] ** 2 * syy
    gyy = R[1, 0] ** 2 * sxx + 2 * R[1, 0] * R[1, 1] * sxy + R[1, 1] ** 2 * syy
    gxy = (
        R[0, 0] * R[1, 0] * sxx
        + (R[0, 0] * R[1, 1] + R[0, 1] * R[1, 0]) * sxy
        + R[0, 1] * R[1, 1] * syy
    )
    return gx, gy, gxx, gyy, gxy


# Points with |y_local| <= _ON_ELEMENT * (half_length + |xi|) are on the element (to
# rounding): the kernels return the average of the two sides there. The slip
# formula does this for y == 0 exactly; the force formula is evaluated at
# y = +-_TINY and averaged.
_ON_ELEMENT = 1e-12
_TINY = 1e-300


@njit(parallel=True, cache=True, error_model="numpy")
def _slip_planestrain_numba(
    x_obs, y_obs, x_centers, y_centers, x1, y1, x2, y2, half_lengths, rot_mats, mu, nu
):
    """Quadratic slip, plane strain: U (n_obs, 3 n_els, 2, 2), S (n_obs, 3 n_els, 3, 2)."""
    n_obs = x_obs.shape[0]
    n_els = x_centers.shape[0]
    U = np.zeros((n_obs, 3 * n_els, 2, 2))
    S = np.zeros((n_obs, 3 * n_els, 3, 2))
    for i in prange(n_obs):
        f = np.empty((7, 3))
        for e in range(n_els):
            R = rot_mats[e]
            # pick the nearest endpoint (x = s a) and work relative to it
            xc = R[0, 0] * (x_obs[i] - x_centers[e]) + R[1, 0] * (y_obs[i] - y_centers[e])
            s = 1.0 if xc >= 0 else -1.0
            dx = x_obs[i] - (x2[e] if s > 0 else x1[e])
            dy = y_obs[i] - (y2[e] if s > 0 else y1[e])
            xi = R[0, 0] * dx + R[1, 0] * dy  # local = R^T (global - endpoint)
            yl = R[0, 1] * dx + R[1, 1] * dy
            if abs(yl) <= _ON_ELEMENT * (half_lengths[e] + abs(xi)):
                yl = 0.0  # on the element: two-sided average
            _quadratic_slip_f(xi, yl, half_lengths[e], nu, s, f)
            for node in range(3):
                for l in range(2):
                    loc = _slip_local(f, node, yl, mu, nu, 1.0 - l, float(l))
                    g = _to_global(R, loc[0], loc[1], loc[2], loc[3], loc[4])
                    j = 3 * e + node
                    U[i, j, 0, l] = g[0]
                    U[i, j, 1, l] = g[1]
                    S[i, j, 0, l] = g[2]
                    S[i, j, 1, l] = g[3]
                    S[i, j, 2, l] = g[4]
    return U, S


def _slip_planestrain_numpy(
    x_obs, y_obs, x_centers, y_centers, x1, y1, x2, y2, half_lengths, rot_mats, mu, nu
):
    """Same as _slip_planestrain_numba, vectorized over observation points."""
    n_obs, n_els = x_obs.shape[0], x_centers.shape[0]
    U = np.zeros((n_obs, 3 * n_els, 2, 2))
    S = np.zeros((n_obs, 3 * n_els, 3, 2))
    f = np.empty((7, 3, n_obs))
    with np.errstate(divide="ignore", invalid="ignore"):
        for e in range(n_els):
            R = rot_mats[e]
            xc = R[0, 0] * (x_obs - x_centers[e]) + R[1, 0] * (y_obs - y_centers[e])
            s = np.where(xc >= 0, 1.0, -1.0)
            dx = x_obs - np.where(s > 0, x2[e], x1[e])
            dy = y_obs - np.where(s > 0, y2[e], y1[e])
            xi = R[0, 0] * dx + R[1, 0] * dy
            yl = R[0, 1] * dx + R[1, 1] * dy
            yl = np.where(np.abs(yl) <= _ON_ELEMENT * (half_lengths[e] + np.abs(xi)), 0.0, yl)
            _quadratic_slip_f.py_func(xi, yl, half_lengths[e], nu, s, f)
            for node in range(3):
                for l in range(2):
                    loc = _slip_local.py_func(f, node, yl, mu, nu, 1.0 - l, float(l))
                    g = _to_global.py_func(R, *loc)
                    j = 3 * e + node
                    U[:, j, 0, l], U[:, j, 1, l] = g[0], g[1]
                    S[:, j, 0, l], S[:, j, 1, l], S[:, j, 2, l] = g[2], g[3], g[4]
    return U, S


@njit(parallel=True, cache=True, error_model="numpy")
def _force_planestrain_numba(x_obs, y_obs, x_centers, y_centers, half_lengths, rot_mats, mu, nu):
    """Linear force, plane strain: U (n_obs, 2 n_els, 2, 2), S (n_obs, 2 n_els, 3, 2)."""
    n_obs = x_obs.shape[0]
    n_els = x_centers.shape[0]
    U = np.zeros((n_obs, 2 * n_els, 2, 2))
    S = np.zeros((n_obs, 2 * n_els, 3, 2))
    for i in prange(n_obs):
        g = np.empty((2, 2, 5))
        g2 = np.empty((2, 2, 5))
        for e in range(n_els):
            R = rot_mats[e]
            dx = x_obs[i] - x_centers[e]
            dy = y_obs[i] - y_centers[e]
            xl = R[0, 0] * dx + R[1, 0] * dy
            yl = R[0, 1] * dx + R[1, 1] * dy
            if abs(yl) <= _ON_ELEMENT * (half_lengths[e] + abs(xl)):
                # on the element: average of the two sides
                _linear_force_g(xl, _TINY, half_lengths[e], mu, nu, g)
                _linear_force_g(xl, -_TINY, half_lengths[e], mu, nu, g2)
                for r in range(2):
                    for l in range(2):
                        for c in range(5):
                            g[r, l, c] = 0.5 * (g[r, l, c] + g2[r, l, c])
            else:
                _linear_force_g(xl, yl, half_lengths[e], mu, nu, g)
            for r in range(2):
                for l in range(2):
                    o = _to_global(R, g[r, l, 0], g[r, l, 1], g[r, l, 2], g[r, l, 3], g[r, l, 4])
                    j = 2 * e + r
                    U[i, j, 0, l] = o[0]
                    U[i, j, 1, l] = o[1]
                    S[i, j, 0, l] = o[2]
                    S[i, j, 1, l] = o[3]
                    S[i, j, 2, l] = o[4]
    return U, S


def _force_planestrain_numpy(x_obs, y_obs, x_centers, y_centers, half_lengths, rot_mats, mu, nu):
    """Same as _force_planestrain_numba, vectorized over observation points."""
    n_obs, n_els = x_obs.shape[0], x_centers.shape[0]
    U = np.zeros((n_obs, 2 * n_els, 2, 2))
    S = np.zeros((n_obs, 2 * n_els, 3, 2))
    g = np.empty((2, 2, 5, n_obs))
    with np.errstate(divide="ignore", invalid="ignore"):
        for e in range(n_els):
            R = rot_mats[e]
            dx, dy = x_obs - x_centers[e], y_obs - y_centers[e]
            xl = R[0, 0] * dx + R[1, 0] * dy
            yl = R[0, 1] * dx + R[1, 1] * dy
            on = np.abs(yl) <= _ON_ELEMENT * (half_lengths[e] + np.abs(xl))
            _linear_force_g.py_func(xl, np.where(on, _TINY, yl), half_lengths[e], mu, nu, g)
            if on.any():  # on the element: average of the two sides
                g2 = np.empty_like(g)
                _linear_force_g.py_func(xl, np.where(on, -_TINY, yl), half_lengths[e], mu, nu, g2)
                g[..., on] = 0.5 * (g[..., on] + g2[..., on])
            for r in range(2):
                for l in range(2):
                    o = _to_global.py_func(R, *g[r, l])
                    j = 2 * e + r
                    U[:, j, 0, l], U[:, j, 1, l] = o[0], o[1]
                    S[:, j, 0, l], S[:, j, 1, l], S[:, j, 2, l] = o[2], o[3], o[4]
    return U, S


@njit(cache=True, error_model="numpy")
def _antiplane_slip_point(xi, y, w):
    """Quadratic antiplane slip at local x = w + xi (relative to the +w endpoint), y:\n    displacement (u1, u2, u3) and displacement gradients (ux1..3, uy1..3) of the 3\n    nodal shape functions (stress = mu * gradient). Scalars or arrays. Generated with\n    sympy from the original closed form, expanded about x = w. For points nearer\n    x = -w use the mirror symmetry (see _antiplane_slip_mirrored)."""
    wm = -xi  # w - x, exact near the endpoint x = w
    wp = 2 * w + xi  # w + x
    R1 = wm**2 + y**2
    R2 = wp**2 + y**2
    L1 = np.log(R1)
    L2 = np.log(R2)
    A1 = np.arctan(wm / y)
    A2 = np.arctan(wp / y)
    x0 = 1/w
    x1 = x0*y
    x2 = 2*x1
    x3 = 4*x0
    x4 = A1*x3
    x5 = A2*x3
    x6 = y**2
    x7 = w**2
    x8 = 1/x7
    x9 = 3*x8
    x10 = x6*x9
    x11 = xi**2
    x12 = x11*x9
    x13 = x9*y
    x14 = L2*x13
    x15 = L1*x13
    x16 = -A1*x10 + A1*x12 - A2*x10 + A2*x12 + 6*x1 - x14*xi + x15*xi
    x17 = 1/np.pi
    x18 = (3/16)*x17
    x19 = 9*x8
    x20 = x11*x19
    x21 = 18*x0
    x22 = A1*x21
    x23 = A2*x21
    x24 = L1*x19*y
    x25 = 5*A1 + 5*A2
    x26 = (1/8)*x17
    x27 = 4*x1
    x28 = 8*x0
    x29 = A1*x28
    x30 = A2*x28
    x31 = 1/R1
    x32 = x31*y
    x33 = 1/R2
    x34 = x33*y
    x35 = x8*xi
    x36 = 6*x35
    x37 = A1*x36 + A2*x36 - x14 + x15
    x38 = 18*x35
    x39 = x33*xi
    x40 = w*x33
    x41 = 5*x39 + 10*x40
    x42 = x8*y
    x43 = 6*x42
    x44 = A1*x43 + A2*x43 - 3*L1*x8*xi + L2*x9*xi - 12*x0
    x45 = 9*x0
    x46 = -5*x31*xi
    x47 = x19*xi
    x48 = 18*x42
    u1 = x18*(A1 + A2 + L1*x2 - L2*x2 + x16 + x4*xi + x5*xi)
    u2 = x26*(-A1*x20 + 9*A1*x6*x8 - A2*x20 + 9*A2*x6*x8 - 9*L1*x1 + 9*L2*x0*y + 9*L2*x8*xi*y - 18*x1 - x22*xi - x23*xi - x24*xi - x25)
    u3 = x18*(L1*x27 - L2*x27 + x16 + x25 + x29*xi + x30*xi)
    ux1 = x18*(-x32 + 5*x34 + x37 + x4 + x5)
    ux2 = x26*(-A1*x38 - A2*x38 + 9*L2*x8*y + 20*w*x31*x33*xi*y - x22 - x23 - x24 + 20*x31*x33*x7*y)
    ux3 = x18*(x29 + x30 - 5*x32 + x34 + x37)
    uy1 = x18*(2*L1*x0 - 2*L2*x0 + x31*xi - x41 - x44)
    uy2 = x26*(A1*x48 + A2*x48 - L1*x45 - L1*x47 + L2*x45 + L2*x47 - 36*x0 + x41 + x46)
    uy3 = x18*(4*L1*x0 - L2*x3 - x39 - 2*x40 - x44 - x46)
    return u1, u2, u3, ux1, ux2, ux3, uy1, uy2, uy3


# Antiplane: the formula is expanded about x = +w only. A point nearer x = -w is
# evaluated at the mirror image (-x, y), with shape functions 1 and 3 swapped and
# the x-derivatives negated (exact symmetry of the element). xi is then measured
# from the start node: x = -w + xi, mirror xi' = -xi.
_MIRROR = np.array([2, 1, 0, 5, 4, 3, 8, 7, 6])
_MIRROR_SIGN = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0])


@njit(cache=True, error_model="numpy")
def _antiplane_slip_values(xi, y, w, s):
    """The 9 outputs of _antiplane_slip_point at x = s w + xi (s = +-1), scalars."""
    v = _antiplane_slip_point(s * xi, y, w)
    out = np.empty(9)
    for k in range(9):
        if s > 0:
            out[k] = v[k]
        else:
            out[k] = _MIRROR_SIGN[k] * v[_MIRROR[k]]
    return out


@njit(parallel=True, cache=True, error_model="numpy")
def _slip_antiplane_numba(
    x_obs, y_obs, x_centers, y_centers, x1, y1, x2, y2, half_lengths, rot_mats, mu
):
    """Quadratic slip, antiplane: U (n_obs, 3 n_els, 1), S (n_obs, 3 n_els, 2)."""
    n_obs = x_obs.shape[0]
    n_els = x_centers.shape[0]
    U = np.zeros((n_obs, 3 * n_els, 1))
    S = np.zeros((n_obs, 3 * n_els, 2))
    for i in prange(n_obs):
        for e in range(n_els):
            R = rot_mats[e]
            w = half_lengths[e]
            # nearest endpoint (x = s w); local coordinates relative to it
            xc = R[0, 0] * (x_obs[i] - x_centers[e]) + R[1, 0] * (y_obs[i] - y_centers[e])
            s = 1.0 if xc >= 0 else -1.0
            dx = x_obs[i] - (x2[e] if s > 0 else x1[e])
            dy = y_obs[i] - (y2[e] if s > 0 else y1[e])
            xi = R[0, 0] * dx + R[1, 0] * dy
            y = R[0, 1] * dx + R[1, 1] * dy
            if abs(y) <= _ON_ELEMENT * (w + abs(xi)):  # on the element: two-sided average
                v = 0.5 * (
                    _antiplane_slip_values(xi, _TINY, w, s)
                    + _antiplane_slip_values(xi, -_TINY, w, s)
                )
            else:
                v = _antiplane_slip_values(xi, y, w, s)
            for k in range(3):
                gx = mu * v[3 + k]
                gy = mu * v[6 + k]
                U[i, 3 * e + k, 0] = v[k]
                S[i, 3 * e + k, 0] = R[0, 0] * gx + R[0, 1] * gy
                S[i, 3 * e + k, 1] = R[1, 0] * gx + R[1, 1] * gy
    return U, S


def _slip_antiplane_numpy(
    x_obs, y_obs, x_centers, y_centers, x1, y1, x2, y2, half_lengths, rot_mats, mu
):
    """Same as _slip_antiplane_numba, vectorized over observation points."""
    n_obs, n_els = x_obs.shape[0], x_centers.shape[0]
    U = np.zeros((n_obs, 3 * n_els, 1))
    S = np.zeros((n_obs, 3 * n_els, 2))
    f = _antiplane_slip_point.py_func
    with np.errstate(divide="ignore", invalid="ignore"):
        for e in range(n_els):
            R = rot_mats[e]
            w = half_lengths[e]
            xc = R[0, 0] * (x_obs - x_centers[e]) + R[1, 0] * (y_obs - y_centers[e])
            s = np.where(xc >= 0, 1.0, -1.0)
            dx = x_obs - np.where(s > 0, x2[e], x1[e])
            dy = y_obs - np.where(s > 0, y2[e], y1[e])
            xi = R[0, 0] * dx + R[1, 0] * dy
            y = R[0, 1] * dx + R[1, 1] * dy
            on = np.abs(y) <= _ON_ELEMENT * (w + np.abs(xi))
            neg = s < 0

            def values(yy):
                v = np.array(f(s * xi, yy, w))  # mirrored for points nearer -w
                v[:, neg] = _MIRROR_SIGN[:, None] * v[_MIRROR][:, neg]
                return v

            v = values(np.where(on, _TINY, y))
            if on.any():  # on the element: two-sided average
                v[:, on] = 0.5 * (v[:, on] + values(np.where(on, -_TINY, y))[:, on])
            for k in range(3):
                gx, gy = mu * v[3 + k], mu * v[6 + k]
                U[:, 3 * e + k, 0] = v[k]
                S[:, 3 * e + k, 0] = R[0, 0] * gx + R[0, 1] * gy
                S[:, 3 * e + k, 1] = R[1, 0] * gx + R[1, 1] * gy
    return U, S


@njit(cache=True, error_model="numpy")
def _antiplane_force_point(x, y, w):
    """Linear antiplane force at local (x, y) of an element with half-length w:
    mu * displacement (u_1, u_2) and stresses (ux_1, ux_2, uy_1, uy_2) of the 2
    ramps (0: (w+s)/2w, 1: (w-s)/2w). Scalars or arrays. Formulas from the
    original get_displacement_stress_kernel_force_antiplane, unchanged."""
    # Displacement kernels (u1, u2)
    u_1 = (
        (1 / 16)
        * np.pi ** (-1)
        * w ** (-1)
        * (
            (-4) * w * (2 * w + x)
            + 4 * (w + x) * y * np.arctan((w - x) / y)
            + 4 * (w + x) * y * np.arctan((w + x) / y)
            + ((w + (-1) * x) * (3 * w + x) + y**2)
            * np.log((w + (-1) * x) ** 2 + y**2)
            + (w + x + (-1) * y) * (w + x + y) * np.log((w + x) ** 2 + y**2)
        )
    )

    u_2 = (
        (1 / 16)
        * np.pi ** (-1)
        * w ** (-1)
        * (
            4 * w * ((-2) * w + x)
            + 4 * (w + (-1) * x) * y * np.arctan((w - x) / y)
            + 4 * (w + (-1) * x) * y * np.arctan((w + x) / y)
            + (w + (-1) * x + (-1) * y)
            * (w + (-1) * x + y)
            * np.log((w + (-1) * x) ** 2 + y**2)
            + ((3 * w + (-1) * x) * (w + x) + y**2) * np.log((w + x) ** 2 + y**2)
        )
    )

    ux_1 = (
        (1 / 8)
        * np.pi ** (-1)
        * w ** (-1)
        * (
            (-4) * w
            + 2 * y * (np.arctan((w - x) / y) + np.arctan((w + x) / y))
            + (-1) * (w + x) * np.log((w + (-1) * x) ** 2 + y**2)
            + (w + x) * np.log((w + x) ** 2 + y**2)
        )
    )

    ux_2 = (
        (-1 / 8)
        * np.pi ** (-1)
        * w ** (-1)
        * (
            (-4) * w
            + 2 * y * (np.arctan((w - x) / y) + np.arctan((w + x) / y))
            + (w + (-1) * x)
            * (
                np.log((w + (-1) * x) ** 2 + y**2)
                + (-1) * np.log((w + x) ** 2 + y**2)
            )
        )
    )

    uy_1 = (
        (1 / 8)
        * np.pi ** (-1)
        * w ** (-1)
        * (
            2 * (w + x) * (np.arctan((w - x) / y) + np.arctan((w + x) / y))
            + y
            * (
                np.log((w + (-1) * x) ** 2 + y**2)
                + (-1) * np.log((w + x) ** 2 + y**2)
            )
        )
    )

    uy_2 = (
        (1 / 8)
        * np.pi ** (-1)
        * w ** (-1)
        * (
            2 * (w + (-1) * x) * (np.arctan((w - x) / y) + np.arctan((w + x) / y))
            + y
            * (
                (-1) * np.log((w + (-1) * x) ** 2 + y**2)
                + np.log((w + x) ** 2 + y**2)
            )
        )
    )

    return u_1, u_2, ux_1, ux_2, uy_1, uy_2


@njit(parallel=True, cache=True, error_model="numpy")
def _force_antiplane_numba(x_obs, y_obs, x_centers, y_centers, half_lengths, rot_mats, mu):
    """Linear force, antiplane: U (n_obs, 2 n_els, 1), S (n_obs, 2 n_els, 2)."""
    n_obs = x_obs.shape[0]
    n_els = x_centers.shape[0]
    U = np.zeros((n_obs, 2 * n_els, 1))
    S = np.zeros((n_obs, 2 * n_els, 2))
    for i in prange(n_obs):
        for e in range(n_els):
            R = rot_mats[e]
            w = half_lengths[e]
            dx = x_obs[i] - x_centers[e]
            dy = y_obs[i] - y_centers[e]
            x = R[0, 0] * dx + R[1, 0] * dy
            y = R[0, 1] * dx + R[1, 1] * dy
            if abs(y) <= _ON_ELEMENT * (w + abs(x)):  # on the element: two-sided average
                vp = _antiplane_force_point(x, _TINY, w)
                vm = _antiplane_force_point(x, -_TINY, w)
                v = [0.5 * (vp[k] + vm[k]) for k in range(6)]
            else:
                vt = _antiplane_force_point(x, y, w)
                v = [vt[k] for k in range(6)]
            for r in range(2):
                U[i, 2 * e + r, 0] = v[r] / mu
                S[i, 2 * e + r, 0] = R[0, 0] * v[2 + r] + R[0, 1] * v[4 + r]
                S[i, 2 * e + r, 1] = R[1, 0] * v[2 + r] + R[1, 1] * v[4 + r]
    return U, S


def _force_antiplane_numpy(x_obs, y_obs, x_centers, y_centers, half_lengths, rot_mats, mu):
    """Same as _force_antiplane_numba, vectorized over observation points."""
    n_obs, n_els = x_obs.shape[0], x_centers.shape[0]
    U = np.zeros((n_obs, 2 * n_els, 1))
    S = np.zeros((n_obs, 2 * n_els, 2))
    f = _antiplane_force_point.py_func
    with np.errstate(divide="ignore", invalid="ignore"):
        for e in range(n_els):
            R = rot_mats[e]
            w = half_lengths[e]
            dx, dy = x_obs - x_centers[e], y_obs - y_centers[e]
            x = R[0, 0] * dx + R[1, 0] * dy
            y = R[0, 1] * dx + R[1, 1] * dy
            on = np.abs(y) <= _ON_ELEMENT * (w + np.abs(x))
            v = np.array(np.broadcast_arrays(*f(x, np.where(on, _TINY, y), w)))
            if on.any():  # on the element: two-sided average
                vm = np.array(np.broadcast_arrays(*f(x, np.where(on, -_TINY, y), w)))
                v[:, on] = 0.5 * (v[:, on] + vm[:, on])
            for r in range(2):
                U[:, 2 * e + r, 0] = v[r] / mu
                S[:, 2 * e + r, 0] = R[0, 0] * v[2 + r] + R[0, 1] * v[4 + r]
                S[:, 2 * e + r, 1] = R[1, 0] * v[2 + r] + R[1, 1] * v[4 + r]
    return U, S


# =============================================================================
# Kernel API in three levels (see notes/tasks.md section 7)
#   level 1  Mesh + get_kernels              (what users work with)
#   level 2  get_slip_kernels, get_force_kernels
#   level 3  element_kernels_slip/force x basis_transform
# =============================================================================

_GEOMETRIES = ("antiplane", "planestrain")
_KINDS = ("slip", "force")  # block order along the source axis at level 1
_ELEMENT_BASIS = {"slip": "quadratic", "force": "linear"}
_DEFAULT_BASIS = {"slip": "quadratic", "force": "hat"}  # Mesh defaults
_NODES = {"slip": 3, "force": 2}  # nodes per element of the element basis
_BASES = {
    "slip": ("quadratic", "constant", "hat"),
    "force": ("hat", "quadratic", "linear", "constant", "trapezoid"),
}
_PATCH_BASES = ("hat", "trapezoid")
# frame of the slip-gradient continuity rows at ordinary (two-element) nodes (notes/curved_faults_theory.md):
# "local" (each element's own t, n components; admits every rigid motion of a polygon), "global" (x, y; the rows
# before 2026-12, which exclude the rigid rotations of a curved polygon: first-order shear on curved faults) or
# "auto" (local at the smooth nodes of prescribed-slip faults, global elsewhere: `slip_gradient_global_points`)
_SLIP_GRADIENT_FRAMES = ("auto", "local", "global")
DEFAULT_SLIP_GRADIENT_FRAME = "auto"
# "auto": a two-element node is a corner if its kink angle exceeds CORNER_MIN_ANGLE and CORNER_RATIO times the
# kink angle of each neighbouring two-element node along the chain (an isolated bend, not a resolved curve)
CORNER_RATIO = 2.0
CORNER_MIN_ANGLE = np.deg2rad(5.0)
# ... and every kink above CORNER_MAX_CURVE_ANGLE is a corner (a curve resolved by 8 or fewer elements per turn is
# not resolved); this keeps adjacent corners, e.g. a closure loop with one element per side, from hiding each other
CORNER_MAX_CURVE_ANGLE = np.deg2rad(45.0)


def _check_gradient_frame(frame):
    frame = DEFAULT_SLIP_GRADIENT_FRAME if frame is None else frame
    if frame not in _SLIP_GRADIENT_FRAMES:
        raise ValueError(f"slip_gradient_frame must be one of {_SLIP_GRADIENT_FRAMES}, got {frame!r}")
    return frame


def slip_gradient_corners(els, ratio=None, min_angle=None):
    """Two-element nodes of a mesh that are corners: (k, 2) points.

    The kink angle at a node shared by exactly two elements is the angle between their tangents (0 on a straight
    run). A node is a corner if its angle exceeds `min_angle` (CORNER_MIN_ANGLE, 5 degrees) and `ratio`
    (CORNER_RATIO, 2) times the angle at each neighbouring two-element node (the other ends of its two elements;
    tips and junctions count as 0): an isolated bend, which refinement does not smooth. Every kink above
    CORNER_MAX_CURVE_ANGLE (45 degrees) is a corner too, so that neighbouring corners (a closure loop with one
    element per side) do not hide each other. Nodes on a resolved
    curve (neighbouring angles alike, e.g. every node of a regular polygon) are not corners. Corners are bends,
    not curvature: `chord_angles` and `IrregularCurvedFaultWarning` leave them out (notes/curved_faults_theory.md).
    The gradient rows at a corner follow the same rule as anywhere else (`slip_gradient_global_points`)."""
    ratio = CORNER_RATIO if ratio is None else ratio
    min_angle = CORNER_MIN_ANGLE if min_angle is None else min_angle
    at = _nodes_to_elements(els)
    x1, y1 = np.asarray(els.x1, float), np.asarray(els.y1, float)
    x2, y2 = np.asarray(els.x2, float), np.asarray(els.y2, float)
    t = np.column_stack([x2 - x1, y2 - y1])
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    angle = {}
    for q, es in at.items():
        if len(es) == 2:
            a, b = sorted(es)
            angle[q] = float(np.arccos(np.clip(t[a] @ t[b], -1.0, 1.0)))
    corners = []
    for q, th in angle.items():
        if th <= min_angle:
            continue
        nb = [angle.get(r, 0.0) for e in at[q]
              for r in ((float(x1[e]), float(y1[e])), (float(x2[e]), float(y2[e]))) if r != q]
        if th > CORNER_MAX_CURVE_ANGLE + 1e-9 or th > ratio * max(nb + [0.0]):  # tolerance: a regular octagon
            corners.append(q)
    return np.array(corners, float).reshape(-1, 2)


def slip_gradient_global_points(els, prescribed=None):
    """Nodes that keep the global-frame gradient rows under slip_gradient_frame="auto": (k, 2) points.

    When `prescribed` (bool per element: slip prescribed on both components, bc_type "s") is given, every node not
    shared only by prescribed-slip elements; none otherwise. Where the slip is given the rows alone decide how it
    is represented, and the local rows admit every rigid motion, at a smooth node, a corner or a junction alike
    (notes/curved_faults_theory.md C.4, C.6). Where the slip is solved (a free surface, a traction-loaded crack, a
    displacement boundary) the boundary rows decide it and the element-mean traction rows are already second order;
    those nodes keep the former rows."""
    pts = []
    if prescribed is not None:
        prescribed = np.asarray(prescribed, bool)
        for q, es in _nodes_to_elements(els).items():
            if len(es) >= 2 and not prescribed[list(es)].all():  # two-element nodes and junctions
                pts.append(q)
    return np.array(pts, float).reshape(-1, 2)


IRREGULAR_RATIO = 1.25  # IrregularCurvedFaultWarning: neighbour length ratio on a curved prescribed-slip fault
IRREGULAR_MIN_ANGLE = 1e-3  # ... at kinks above this angle (radians); corners excluded


def _kink_table(els):
    """{node point: (e_a, e_b, signed-free kink angle)} for nodes shared by exactly two elements."""
    out = {}
    x1, y1 = np.asarray(els.x1, float), np.asarray(els.y1, float)
    x2, y2 = np.asarray(els.x2, float), np.asarray(els.y2, float)
    t = np.column_stack([x2 - x1, y2 - y1])
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    for q, es in _nodes_to_elements(els).items():
        if len(es) == 2:
            a, b = sorted(es)
            out[q] = (a, b, float(np.arccos(np.clip(t[a] @ t[b], -1.0, 1.0))))
    return out


def chord_angles(els):
    """Angle phi_e that each element subtends on the curve its polygon approximates (n_els,): the kink angle at
    each two-element end node, shared in proportion to the two lengths (curvature kink / mean length, times
    half the element), doubled where only one end has such a node; zero for an element with none. Corners
    (`slip_gradient_corners`) are bends, not curvature, and count as no node. Exact to O(phi^3) on any polygon
    inscribed in a circle."""
    h = np.asarray(els.lengths, float)
    corners = {tuple(q) for q in slip_gradient_corners(els)}
    share = np.zeros(len(h))
    count = np.zeros(len(h))
    for q, (a, b, th) in _kink_table(els).items():
        if q in corners:
            continue
        for e, o in ((a, b), (b, a)):
            share[e] += th * h[e] / (h[e] + h[o])
            count[e] += 1
    return np.where(count == 1, 2 * share, share)


def chord_slip(els, values):
    """Slip values at the element centres of a polygon that are consistent with a slip given on the smooth curve
    it approximates: `values` (n_els, 2) local (shear, normal) times cos(phi_e / 2) (`chord_angles`).

    A rigid rotation or a uniform dilatation of a curve has, on each chord, the components of the curve value
    times cos(phi_e / 2): the chord's centre lies inside the curve by its sagitta. On an even or smoothly graded
    mesh the factor varies smoothly and the plain curve values converge at second order with a smaller error
    (use them). Where neighbouring elements differ in length (a jittered or irregular mesh) the factor jumps
    from element to element, the plain values are not the sampling of one smooth slip, and the shear traction
    does not converge (`IrregularCurvedFaultWarning`); these values restore second-order convergence (exact on
    an uneven polygon inscribed in a circle). notes/curved_faults_theory.md C.7. The mesh is not changed."""
    v = np.asarray(values, float)
    f = np.cos(chord_angles(els) / 2)
    return v * (f[:, None] if v.ndim == 2 else f)


def _as_point_set(points):
    """A frozenset of (x, y) node points from None, a (k, 2) array or a set; callers convert once per mesh, so the
    per-node lookups stay O(1) (a per-node conversion made the hats O(N^2))."""
    if isinstance(points, frozenset):
        return points
    if points is None:
        return frozenset()
    return frozenset((float(x), float(y)) for x, y in np.asarray(points, float).reshape(-1, 2))


def _local_gradient_nodes(els, nodes3, gradient_frame, global_points=None):
    """Per label_nodes index (3 e + k) in `nodes3`: True where the slip-gradient row is in the local frame.
    global_points (auto): the nodes that keep the global rows (default: none)."""
    frame = _check_gradient_frame(gradient_frame)
    nodes3 = np.asarray(nodes3, int).ravel()
    if frame != "auto":
        return np.full(len(nodes3), frame == "local")
    cs = _as_point_set(global_points)
    if not cs:
        return np.ones(len(nodes3), bool)
    e, k = nodes3 // 3, nodes3 % 3
    px = np.where(k == 0, np.asarray(els.x1, float)[e], np.asarray(els.x2, float)[e])
    py = np.where(k == 0, np.asarray(els.y1, float)[e], np.asarray(els.y2, float)[e])
    return np.array([(float(a), float(b)) not in cs for a, b in zip(px, py)], bool)
# force bases built on the quadratic-force element DOFs (node values at x1, midpoint, x2; `force_quadratic`); the
# others ("linear", "constant", "trapezoid") on the linear ramps
_QUADRATIC_FORCE = ("quadratic", "hat")


def _element_nodes(kind, basis):
    """Element-basis DOFs per element (and direction) under `basis`: 3 for slip and for quadratic forces, 2 for the
    linear-ramp force bases."""
    return 3 if kind == "slip" or basis in _QUADRATIC_FORCE else 2


def _is_element_basis(kind, basis):
    """The basis is the element basis itself (identity transform): quadratic slip, linear or quadratic force."""
    return basis == _ELEMENT_BASIS[kind] or (kind == "force" and basis == "quadratic")
_BC_TYPES = ("s", "u", "u_local", "t", "t_local", "h")
_BC_FOR = {"slip": ("s", "u", "u_local", "t", "t_local"), "force": ("h", "u", "u_local", "t", "t_local")}
# accepted spellings of the global types; stored (and written back) as "u" and "t"
_BC_ALIASES = {"u_global": "u", "t_global": "t"}


def _canonical_bc_types(bc_type, source):
    """Map the aliases ("u_global", "t_global") to "u", "t" and check the types."""
    bc_type = np.asarray(bc_type).astype(str)
    for a, c in _BC_ALIASES.items():
        bc_type = np.where(bc_type == a, c, bc_type)
    bad = sorted(set(bc_type.ravel().tolist()) - set(_BC_TYPES))
    if bad:
        raise ValueError(f"{source}: unknown bc_type {bad}; choose from {_BC_TYPES} "
                         f"(or the aliases {tuple(_BC_ALIASES)})")
    return bc_type
_HAS_NUMBA_KERNEL = {
    ("antiplane", "slip"): True,
    ("antiplane", "force"): True,
    ("planestrain", "slip"): True,
    ("planestrain", "force"): True,
}
_COMPONENTS = {
    "antiplane": (("uz",), ("sxz", "syz"), ()),
    "planestrain": (("ux", "uy"), ("sxx", "syy", "sxy"), ("t", "n")),
}


@dataclass
class KernelInfo:
    """Describes the arrays returned by the kernel functions.

    Axes of U and S: (observation, source coefficient, component[, direction]).
    The direction axis exists only in plane strain: "t" is along the element
    (shear slip or tangential force) and "n" is the element normal, both in the
    element-local frame. Components are in the global x-y frame.

    Per source coefficient j (axis 1): `src_label[j]` is "s" (slip) or "f"
    (force); `src_index[j]` is the global element index, or the connectivity
    row for patch bases; `src_node[j]` is the node of the element basis, or -1
    for constant and patch bases. At the mesh level, slip comes before force.
    Quadratic slip coefficients are slip values at s = -2w/3, 0, +2w/3 along the
    element (not at its end points); linear force coefficients are the ramps
    (w+s)/2w and (w-s)/2w, i.e. force at the end and start node.
    """

    geometry: str
    basis: dict
    mu: float
    nu: object
    backend: str
    n_obs: int
    displacement_components: tuple
    stress_components: tuple
    directions: tuple
    src_label: np.ndarray = field(repr=False)
    src_index: np.ndarray = field(repr=False)
    src_node: np.ndarray = field(repr=False)

    @property
    def n_src(self):
        return len(self.src_label)

    def _shape(self, components):
        extra = (len(self.directions),) if self.directions else ()
        return (self.n_obs, self.n_src, len(components)) + extra

    @property
    def u_shape(self):
        return self._shape(self.displacement_components)

    @property
    def s_shape(self):
        return self._shape(self.stress_components)

    def __str__(self):
        dirs = f", direction{list(self.directions)}" if self.directions else ""
        nu = f", nu={self.nu}" if self.nu is not None else ""
        lines = [
            f"KernelInfo: {self.geometry}, basis={self.basis}, backend={self.backend}, "
            f"mu={self.mu}{nu}",
            f"  U {self.u_shape}: (obs, src, component{list(self.displacement_components)}{dirs})",
            f"  S {self.s_shape}: (obs, src, component{list(self.stress_components)}{dirs})",
        ]
        for kind in _KINDS:
            sel = self.src_label == kind[0]
            if not sel.any():
                continue
            first = int(np.flatnonzero(sel)[0])
            unit = "patches" if self.basis[kind] in _PATCH_BASES else "elements"
            lines.append(
                f"  src {first}:{first + int(sel.sum())} -> {kind}, {self.basis[kind]} basis "
                f"on {len(np.unique(self.src_index[sel]))} {unit}"
            )
        if self.directions:
            lines.append(
                "  directions are element-local (t = along element, n = normal); a system "
                "block S[:, :, k, :].reshape(n_obs, -1) has columns [t0, n0, t1, n1, ...]"
            )
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------------


def _els_arrays(els):
    return tuple(
        np.ascontiguousarray(getattr(els, name), dtype=float)
        for name in ("x_centers", "y_centers", "half_lengths", "rot_mats", "rot_mats_inv")
    )


def _obs(x_obs, y_obs):
    xo = np.ascontiguousarray(x_obs, dtype=float).ravel()
    yo = np.ascontiguousarray(y_obs, dtype=float).ravel()
    if xo.shape != yo.shape:
        raise ValueError(f"x_obs and y_obs differ in size: {xo.size} vs {yo.size}")
    return xo, yo


def _check_numba(use_numba):
    """Resolve use_numba: None (the default) means numba when it is installed, unless the
    environment variable BEMCS_NUMBA=0. True requires numba; False forces plain numpy."""
    if use_numba is None:
        return NUMBA_AVAILABLE and os.environ.get("BEMCS_NUMBA", "1") != "0"
    if use_numba and not NUMBA_AVAILABLE:
        raise ImportError("use_numba=True needs numba, which is not installed")
    return bool(use_numba)


def _check_material(geometry, mu, nu):
    if geometry not in _GEOMETRIES:
        raise ValueError(f"geometry must be one of {_GEOMETRIES}, got {geometry!r}")
    if not np.isscalar(mu) or not mu > 0:
        raise ValueError(f"mu must be a positive scalar (reference shear modulus), got {mu!r}")
    if geometry == "planestrain":
        if nu is None:
            raise TypeError("nu is required for planestrain")
        if not np.isscalar(nu) or not -1 < nu < 0.5:
            raise ValueError(f"nu must be a scalar in (-1, 0.5), got {nu!r}")


def _reference_mu(mu, background=None):
    """The reference shear modulus of the kernels: `mu` if given, else that of the
    background field (`uniform_background` records it), else 1. The solution of a mesh
    with element moduli does not depend on it (only the units of the kernels do)."""
    bg_mu = getattr(background, "mu", None)
    if mu is None:
        return 1.0 if bg_mu is None else float(bg_mu)
    if bg_mu is not None and not np.isclose(float(mu), float(bg_mu)):
        raise ValueError(f"mu = {mu} differs from the reference modulus of the background field "
                         f"({bg_mu}); build both with the same mu, or leave mu out")
    return mu


_ELEMENT_COLUMN = re.compile(r"^e(\d+)$")


def _connectivity_table(d, source):
    """(conn, bc) from a connectivity table (pandas DataFrame with named columns).

    Element columns e1, e2, e3[, e4, ...]: the patch, centre in e2; e4 and up are the extra
    branches at a triple junction (-1 or empty where unused). Optional boundary-condition
    columns, applied at the centre element e2, named as in a mesh file:
    BC_type_1, value_1, BC_type_2, value_2 (plane strain, per component), or
    BC_type, value[, value2] (the same type on both components; antiplane uses one).
    bc is None without BC columns, else (bc_type (n, 2) str, bc_value (n, 2) float)."""
    d = d.rename(columns=lambda c: str(c).strip())
    ecols = sorted((c for c in d.columns if _ELEMENT_COLUMN.match(c)),
                   key=lambda c: int(_ELEMENT_COLUMN.match(c).group(1)))
    if [int(_ELEMENT_COLUMN.match(c).group(1)) for c in ecols] != list(range(1, len(ecols) + 1)) \
            or len(ecols) < 3:
        raise ValueError(f"{source}: element columns must be e1, e2, e3[, e4, ...], got {ecols}")
    e = d[ecols].apply(pd.to_numeric, errors="coerce").fillna(-1).to_numpy(float)
    if not np.all(e == np.round(e)):
        raise ValueError(f"{source}: element indices must be integers")
    conn = e.astype(int)
    per_component = {"BC_type_1", "value_1", "BC_type_2", "value_2"}
    if per_component & set(d.columns):
        missing = per_component - set(d.columns)
        if missing or "BC_type" in d.columns:
            raise ValueError(f"{source}: give BC_type_1, value_1, BC_type_2, value_2 (all four), "
                             "or BC_type, value")
        bc_type = np.stack((d["BC_type_1"].astype(str).str.strip().to_numpy(),
                            d["BC_type_2"].astype(str).str.strip().to_numpy()), axis=1)
        bc_value = np.stack((d["value_1"].to_numpy(float), d["value_2"].to_numpy(float)), axis=1)
    elif "BC_type" in d.columns:
        if "value" not in d.columns:
            raise ValueError(f"{source}: a BC_type column needs a value column")
        t = d["BC_type"].astype(str).str.strip().to_numpy()
        bc_type = np.stack((t, t), axis=1)
        v2 = d["value2"].to_numpy(float) if "value2" in d.columns else np.zeros(len(d))
        bc_value = np.stack((d["value"].to_numpy(float), v2), axis=1)
    else:
        return conn, None
    bc_type = _canonical_bc_types(bc_type, source)
    return conn, (bc_type, np.nan_to_num(bc_value))


def _read_connectivity(path):
    """(conn, bc) from a connectivity CSV file, one patch per row (see `_connectivity_table`).
    A file without a header holds element indices only: three columns, or more for
    triple-junction hats (-1 where unused)."""
    with open(path) as fh:
        first = next((ln for ln in fh if ln.strip() and not ln.lstrip().startswith("#")), "")
    cells = [c.strip() for c in first.split(",")]
    if all(pd.to_numeric(pd.Series(cells), errors="coerce").notna()):  # no header
        d = pd.read_csv(path, header=None, comment="#")
        d.columns = [f"e{k + 1}" for k in range(d.shape[1])]
    else:
        d = pd.read_csv(path, comment="#")
    return _connectivity_table(d, path)


def _connectivity_input(v, kind):
    """(conn, bc) from a Mesh connectivity value: a CSV path, a DataFrame, or an int array."""
    if isinstance(v, (str, os.PathLike)):
        return _read_connectivity(v)
    if isinstance(v, pd.DataFrame):
        return _connectivity_table(v, f"connectivity[{kind!r}]")
    return v, None


def _check_connectivity(conn, n_els, kind="slip"):
    """(n_patches, k) int array, k >= 3: the patch e1, e2 (centre), e3, and for slip hats
    the extra branches at a triple junction in columns 4 and up (-1 where unused). Extra
    columns that are all -1 are dropped."""
    c = np.asarray(conn)
    if c.ndim != 2 or c.shape[1] < 3 or not np.issubdtype(c.dtype, np.integer):
        raise ValueError(
            f"connectivity must be an (n_patches, 3) int array (or more columns for triple-junction "
            f"hats), got shape {c.shape} {c.dtype}"
        )
    keep = 3 + max([j + 1 for j in range(c.shape[1] - 3) if (c[:, 3 + j] >= 0).any()], default=0)
    c = c[:, :keep]
    if c.size and ((c[:, :3] < 0).any() or c.max() >= n_els or (c < -1).any()):
        raise ValueError("connectivity has element indices out of range (e1, e2, e3 must be "
                         "elements; extra columns an element or -1)")
    if c.shape[1] > 3 and kind != "slip":
        raise ValueError("only slip hats take extra (triple-junction) columns; force trapezoids "
                         "are chains of 3 elements")
    return c


def _subset_els(els, idx):
    sub = _core.initialize_els()
    for name in ("x1", "y1", "x2", "y2"):
        setattr(sub, name, np.asarray(getattr(els, name), dtype=float)[idx].copy())
    _core.standardize_els_geometry(sub, reorder=False)
    return sub


# ----------------------------------------------------------------------------
# level 3: element kernels and basis transforms
# ----------------------------------------------------------------------------


def element_kernels_slip(x_obs, y_obs, els, *, geometry, mu, nu=None, use_numba=None):
    """Quadratic-slip kernels, 3 nodes per element: U, S in the get_kernels layout.

    Stresses are singular at element end points; the singular parts cancel
    between neighbouring elements only for co-planar elements with continuous
    slip and slip gradient (see `get_kernels`, Notes).
    """
    use_numba = _check_numba(use_numba)
    _check_material(geometry, mu, nu)
    xo, yo = _obs(x_obs, y_obs)
    if geometry == "antiplane":
        driver = _slip_antiplane_numba if use_numba else _slip_antiplane_numpy
        xc, yc, hl, rot, _ = _els_arrays(els)
        x1, y1, x2, y2 = (np.ascontiguousarray(getattr(els, k), dtype=float) for k in ("x1", "y1", "x2", "y2"))
        return driver(xo, yo, xc, yc, x1, y1, x2, y2, hl, rot, float(mu))
    driver = _slip_planestrain_numba if use_numba else _slip_planestrain_numpy
    xc, yc, hl, rot, _ = _els_arrays(els)
    x1, y1, x2, y2 = (np.ascontiguousarray(getattr(els, k), dtype=float) for k in ("x1", "y1", "x2", "y2"))
    return driver(xo, yo, xc, yc, x1, y1, x2, y2, hl, rot, float(mu), float(nu))


def element_kernels_force(x_obs, y_obs, els, *, geometry, mu, nu=None, use_numba=None):
    """Linear-force kernels, 2 ramps per element: U, S in the get_kernels layout.

    Ramp 0 is (w+s)/2w and ramp 1 is (w-s)/2w, with s in [-w, w] along the element.
    """
    use_numba = _check_numba(use_numba)
    _check_material(geometry, mu, nu)
    xo, yo = _obs(x_obs, y_obs)
    n_obs = len(xo)
    if geometry == "antiplane":
        driver = _force_antiplane_numba if use_numba else _force_antiplane_numpy
        xc, yc, hl, rot, _ = _els_arrays(els)
        return driver(xo, yo, xc, yc, hl, rot, float(mu))
    driver = _force_planestrain_numba if use_numba else _force_planestrain_numpy
    xc, yc, hl, rot, _ = _els_arrays(els)
    return driver(xo, yo, xc, yc, hl, rot, float(mu), float(nu))


def _per_element_transform(n_els, n_nodes, weights, geometry):
    """Block-diagonal transform: per element, basis = weights . element nodes."""
    w = np.asarray(weights, dtype=float).reshape(n_nodes, -1)  # (node, n_basis_per_element)
    T = np.kron(np.eye(n_els), w)  # (n_els * n_nodes, n_els * n_basis)
    if geometry == "antiplane":
        return T
    return np.einsum("sb,lm->slbm", T, np.eye(2))


def hat_elements(els, connectivity=None):
    """Element whose centre carries the unit slip of each hat: the middle element of
    each connectivity row, or every non-tip element for one-ring hats."""
    if connectivity is None:
        return np.setdiff1d(np.arange(len(els.x_centers)), tip_elements(els))
    return _check_connectivity(connectivity, len(els.x_centers))[:, 1]


def _nodes_to_elements(els):
    """{(x, y): set of elements with an end node there}."""
    x1, y1 = np.asarray(els.x1, dtype=float), np.asarray(els.y1, dtype=float)
    x2, y2 = np.asarray(els.x2, dtype=float), np.asarray(els.y2, dtype=float)
    at_point = {}
    for e in range(len(x1)):
        for pt in ((x1[e], y1[e]), (x2[e], y2[e])):
            at_point.setdefault(pt, set()).add(e)
    return at_point


def one_ring_support(els, e, at_point=None):
    """Elements of the one-ring hat of element e: e plus every element sharing one of its
    end nodes (3 on a chain, 4 next to a triple junction), as a connectivity row:
    [neighbour at e's start node, e, neighbour at its end node, extra branches...]."""
    at_point = _nodes_to_elements(els) if at_point is None else at_point
    start = sorted(at_point[(float(els.x1[e]), float(els.y1[e]))] - {e})
    end = sorted(at_point[(float(els.x2[e]), float(els.y2[e]))] - {e})
    if not start or not end:
        raise ValueError(f"element {e} is a tip element (an open end node): it has no hat")
    return [start[0], e, end[0]] + start[1:] + end[1:]


def _ring_hat(els, support, e, geometry, gradient_frame=None, global_points=None, blended=()):
    """Hat of element e on `support` (element indices): unit slip at e's centre, the
    `continuity_rows` of the sub-mesh (overlaps, triple junctions; slip and gradient zero
    at open nodes). (len(support), 3, pe, pe) element coefficients.

    `blended` (`_blended_junctions`): a support that holds one element of a near-collinear junction pair but not
    the whole junction is extended by the missing junction elements (the not-a-knot row reads whole elements),
    with zero slip at the added pair element's centre to keep the system square. Returns (support, coefficients) then."""
    pe = 1 if geometry == "antiplane" else 2
    support = list(support)
    zero_at = []
    for i, j, k in blended:
        S = set(support)
        if (i in S or j in S) and not {i, j, k} <= S:
            added = sorted({i, j, k} - S)
            support += added
            # pin the added partner of the pair (zero slip at its centre): pinning the third branch instead would
            # make it vanish and its stretch row trivial (a singular hat)
            zero_at += [q for q in added if q in (i, j) and q != e]
    sub = _subset_els(els, support)
    le = support.index(e)
    A_sub, _ = continuity_rows(sub, kind="slip", geometry=geometry, gradient_frame=gradient_frame,
                               global_points=global_points)
    m_local, _ = slip_node_matrices(sub, geometry=geometry, reference="local")
    M = np.vstack([m_local[pe * (3 * le + 1) : pe * (3 * le + 1) + pe], A_sub]
                  + [m_local[pe * (3 * support.index(k) + 1) : pe * (3 * support.index(k) + 1) + pe] for k in zero_at])
    n_unknowns = 3 * pe * len(support)
    if M.shape != (n_unknowns, n_unknowns):
        raise ValueError(
            f"the hat of element {e} on elements {list(support)} gives a {M.shape[0]} x {n_unknowns} "
            "system: the elements must be e and all its neighbours (its one-ring)"
        )
    rhs = np.zeros((n_unknowns, pe))
    rhs[:pe, :] = np.eye(pe)
    coefs = np.linalg.solve(M, rhs).reshape(len(support), 3, pe, pe)
    return (support, coefs) if blended else coefs


def one_ring_hat_coefficients(els, *, geometry, gradient_frame=None, global_points=None):
    """One-ring hats (notes/tasks.md 7.4): one hat per non-tip element of the mesh.

    Support: the element plus every element sharing one of its end nodes (two
    neighbours at a triple junction). Inside the support: the continuity rows of
    `continuity_rows` on the sub-mesh (overlap and triple-junction rows; slip and
    slip gradient = 0 at every open node, i.e. patch truncations and fault tips).
    Normalisation: unit slip (t or n, local frame) at the element centre. With
    clamped tips the hats span exactly the null space of the mesh continuity
    rows. Returns T as `hat_coefficients` does; hat p belongs to element
    `hat_elements(els)[p]`.
    """
    if geometry not in _GEOMETRIES:
        raise ValueError(f"geometry must be one of {_GEOMETRIES}, got {geometry!r}")
    n_els = len(els.x_centers)
    pe = 1 if geometry == "antiplane" else 2
    centres = hat_elements(els)
    at_point = _nodes_to_elements(els)
    global_points = _as_point_set(global_points)
    blended = _blended_junctions(els, gradient_frame, global_points) if pe == 2 else []
    T = np.zeros((n_els * 3, pe, len(centres), pe))
    for p, e in enumerate(centres):
        support = sorted(one_ring_support(els, e, at_point))
        if blended:
            support, coefs = _ring_hat(els, support, e, geometry, gradient_frame, global_points, blended)
        else:
            coefs = _ring_hat(els, support, e, geometry, gradient_frame, global_points)
        for k, g in enumerate(support):
            T[3 * g : 3 * g + 3, :, p, :] = coefs[k]
    return T[:, 0, :, 0] if geometry == "antiplane" else T


def one_ring_connectivity(els):
    """Connectivity rows of the one-ring hats, one per non-tip element (`one_ring_support`),
    padded with -1 to a common width: 3 columns on chains, 4 where a hat touches a triple
    junction. The explicit form of the default slip layout, e.g. to start a connectivity file."""
    at_point = _nodes_to_elements(els)
    rows = [one_ring_support(els, e, at_point) for e in hat_elements(els)]
    width = max([3] + [len(r) for r in rows])
    return np.array([r + [-1] * (width - len(r)) for r in rows], dtype=int).reshape(-1, width)


def hat_coefficients(els, connectivity=None, *, geometry, gradient_frame=None, global_points=None):
    """Transform from quadratic-slip element DOFs to hat patches.

    connectivity=None: one-ring hats, one per non-tip element, from the mesh
    topology (see `one_ring_hat_coefficients`; covers triple junctions).
    connectivity (n_patches, 3): one hat per row on that chain of 3 elements, with
    unit slip (t or n, local frame) at the centre of the middle element, zero slip
    and slip gradient at the open ends, and continuous slip (global frame) and slip
    gradient (in `gradient_frame`, as in `continuity_rows`) at the two internal nodes;
    on a straight run this equals the one-ring hat of the middle element.
    connectivity (n_patches, k > 3): rows with elements in columns 4 and up (-1 where
    unused) are triple-junction hats: the centre e2 with all its neighbours, e.g.
    [e1, e2, e3, e4] when three elements meet at one end of e2. Their hat is the
    one-ring hat of e2 (`_ring_hat`: the junction continuity rows inside the support).
    Returns (3 n_els, n_patches) in antiplane
    and (3 n_els, 2, n_patches, 2) [dof, direction_in, patch, direction_out] in plane strain.
    """
    if connectivity is None:
        return one_ring_hat_coefficients(els, geometry=geometry, gradient_frame=gradient_frame,
                                         global_points=global_points)
    if geometry not in _GEOMETRIES:
        raise ValueError(f"geometry must be one of {_GEOMETRIES}, got {geometry!r}")
    conn = _check_connectivity(connectivity, len(els.x_centers))
    n_els, n_p = len(els.x_centers), len(conn)
    pe = 1 if geometry == "antiplane" else 2
    n_unknowns = 9 * pe
    T = np.zeros((n_els * 3, pe, n_p, pe))
    global_points = _as_point_set(global_points)
    for p in range(n_p):
        if conn.shape[1] > 3 and (conn[p, 3:] >= 0).any():  # triple-junction hat
            support = [int(g) for g in conn[p] if g >= 0]
            coefs = _ring_hat(els, support, int(conn[p, 1]), geometry, gradient_frame, global_points)
            for local, e in enumerate(support):
                T[3 * e : 3 * e + 3, :, p, :] = coefs[local]
            continue
        sub = _subset_els(els, conn[p, :3])
        index_open, index_overlap, _ = _core.label_nodes(sub, verbose=False)
        m_slip, m_grad = slip_node_matrices(sub, geometry=geometry, reference="global")
        m_local, m_grad_local = slip_node_matrices(sub, geometry=geometry, reference="local")
        rows = [m_local[pe * 4 + c] for c in range(pe)]  # centre of the middle element
        for node in index_open:
            n = int(np.abs(node).item())
            rows += [M[pe * n + c] for M in (m_slip, m_grad) for c in range(pe)]
        for a, b in index_overlap:
            if a != 0 and b != 0:
                sa, sb = np.sign(a), np.sign(b)
            elif a == 0:
                sa, sb = 1, -1
            else:
                sa, sb = -1, 1
            loc = geometry != "antiplane" and _local_gradient_nodes(sub, [abs(a)], gradient_frame, global_points)[0]
            rows += [
                sa * M[pe * abs(a) + c] + sb * M[pe * abs(b) + c]
                for M in (m_slip, m_grad_local if loc else m_grad)
                for c in range(pe)
            ]
        A = np.array(rows)
        if A.shape != (n_unknowns, n_unknowns):
            raise ValueError(
                f"patch {p} ({conn[p, :3].tolist()}) is not a chain of 3 connected elements; next to a "
                "triple junction, list the extra branch in a 4th column (see one_ring_support)"
            )
        rhs = np.zeros((n_unknowns, pe))
        rhs[:pe, :] = np.eye(pe)  # unit slip along each local direction
        coefs = np.linalg.solve(A, rhs).reshape(3, 3, pe, pe)  # (element, node, l_in, m_out)
        for local, e in enumerate(conn[p, :3]):
            T[3 * e : 3 * e + 3, :, p, :] = coefs[local]
    return T[:, 0, :, 0] if geometry == "antiplane" else T


def _chains(els):
    """Ordered chains of connected elements: (list of element indices, closed?).

    Chains run through nodes shared by exactly two elements. A node shared by three or more
    elements is a junction (e.g. a layer interface meeting a vertical material contact):
    every branch is a separate chain ending there (`force_junctions`)."""
    n_els = len(els.x_centers)
    ends = [((float(els.x1[e]), float(els.y1[e])), (float(els.x2[e]), float(els.y2[e]))) for e in range(n_els)]
    at_point = {}
    for e, (a, b) in enumerate(ends):
        at_point.setdefault(a, []).append(e)
        at_point.setdefault(b, []).append(e)
    # chain ends: elements with an end node not shared by exactly two elements (tip or junction)
    tips = {e for e in range(n_els) if any(len(at_point[pt]) != 2 for pt in ends[e])}
    seen, chains = set(), []
    for start in sorted(tips) + list(range(n_els)):
        if start in seen:
            continue
        chain, prev, e = [], None, start
        while e is not None and e not in seen:
            chain.append(e)
            seen.add(e)
            nxt = [o for pt in ends[e] if len(at_point[pt]) == 2
                   for o in at_point[pt] if o != e and o != prev and o not in seen]
            prev, e = e, (nxt[0] if nxt else None)
        closed = start not in tips and len(chain) > 2
        chains.append((chain, closed))
    return chains


def force_junctions(els, labels=None):
    """Nodes shared by three or more force elements ((k, 2) points): junctions of material
    interfaces, e.g. a layer interface meeting a vertical contact. The force density of each
    branch takes its own value there, so every branch ends with an open (free) end, like a
    force chain ending on a free surface (`trapezoid_connectivity` breaks)."""
    f = np.arange(len(els.x_centers)) if labels is None else np.flatnonzero(np.asarray(labels).astype(str) == "f")
    count = {}
    for e in f:
        for p in ((float(els.x1[e]), float(els.y1[e])), (float(els.x2[e]), float(els.y2[e]))):
            count[p] = count.get(p, 0) + 1
    return np.array([p for p, c in count.items() if c > 2], dtype=float).reshape(-1, 2)


def _segment_middles(n, from_end):
    """Middle elements (indices into a segment of n elements) of stride-2 trapezoids:
    1, 3, ... counted from the start, or n - 2, n - 4, ... counted from the end."""
    if from_end:
        return sorted(range(n - 2, 0, -2))
    return list(range(1, n - 1, 2))


def trapezoid_connectivity(els, breaks=None, tol=1e-9):
    """Default trapezoid patches: along each chain of force elements, patches
    (c[i-1], c[i], c[i+1]) centred on every other element (i = 1, 3, 5, ...),
    so consecutive patches share one element: [0, 1, 2], [2, 3, 4], ...
    Closed loops wrap around.

    Every-element (fully overlapping) trapezoids are avoided: their alternating
    combination has zero force density at every element centre, so centre
    collocation cannot control it (a checkerboard near-null mode).

    breaks : (k, 2) array of points, optional
        Chain nodes where the stride restarts, e.g. where a fault crosses the chain
        (`Mesh.fault_crossings`; `Mesh.split_force_trapezoids` builds the global
        connectivity from them). The chain is split there; on each side the stride is
        counted from the break, so collocation points flank it symmetrically (1.5
        elements away) and the two trapezoids next to it share no element (each is
        zero at the break node). Each side also gets a half-hat [e, e, e] on the element
        next to the break (collocated at its centre), so the force takes a free value
        there on either side: the force density jumps at a fault crossing, and tapering
        it to zero cost a factor 10-20 in accuracy in plane strain (notes/tasks.md P2,
        tests/test_fault_crossing.py). A one-element segment between two breaks gets no
        half-hat. Without the restart, a stride that runs through a
        crossing has a collocation point on one side of it only: the interface then
        carries a spurious net force whose far field (log r in antiplane) pollutes
        the whole solution (notes/tasks.md; examples/antiplane/example_Rybicki_layered.py).
        A segment between two breaks (or a closed loop with one break) with an even
        number of elements can be flanked at 1.5 elements at one end only; the other
        end gets 2.5. A break at a chain tip (an open force end, `Mesh.force_open_ends`)
        counts the stride from that tip and adds an open-end patch [e, e, e] for the tip
        element e (see `trapezoid_coefficients`).
    tol : float
        A node is a break if it is within tol times the largest element length of a
        break point.
    """
    breaks = np.zeros((0, 2)) if breaks is None else np.asarray(breaks, float).reshape(-1, 2)
    L = 2 * np.max(np.asarray(els.half_lengths)) if len(els.x_centers) else 1.0

    def is_break(x, y):
        return len(breaks) > 0 and np.hypot(breaks[:, 0] - x, breaks[:, 1] - y).min() < tol * L

    rows = []
    for chain, closed in _chains(els):
        n = len(chain)
        # node k sits between chain[k - 1] and chain[k] (k = 1 .. n - 1; closed: k = 0 too)
        def start_node(i):
            e, prev = chain[i], chain[i - 1]
            for xa, ya in ((els.x1[e], els.y1[e]), (els.x2[e], els.y2[e])):
                for xb, yb in ((els.x1[prev], els.y1[prev]), (els.x2[prev], els.y2[prev])):
                    if xa == xb and ya == yb:
                        return float(xa), float(ya)
            return None

        cuts = [i for i in range(0 if closed else 1, n) if (pt := start_node(i)) is not None and is_break(*pt)]

        def tip_is_break(e, other):
            """The end point of element e not shared with element `other` (a chain tip) is a break."""
            shared = {(els.x1[o], els.y1[o]) for o in other} | {(els.x2[o], els.y2[o]) for o in other}
            return any(is_break(float(xa), float(ya)) for xa, ya in ((els.x1[e], els.y1[e]), (els.x2[e], els.y2[e]))
                       if (xa, ya) not in shared)

        tip_start = not closed and tip_is_break(chain[0], chain[1:2])
        tip_end = not closed and tip_is_break(chain[-1], chain[-2:-1])
        if tip_start:  # open-end patch: a free force value at the chain tip
            rows.append((chain[0],) * 3)
        if tip_end and (n > 1 or not tip_start):
            rows.append((chain[-1],) * 3)
        if not cuts and (tip_start or tip_end):
            for m in _segment_middles(n, from_end=tip_end and not tip_start):
                rows.append((chain[m - 1], chain[m], chain[m + 1]))
            continue
        if not cuts:
            last = n if closed else n - 1
            for i in range(1, last, 2):
                rows.append((chain[i - 1], chain[i], chain[(i + 1) % n]))
            continue
        if closed:  # rotate so that the chain starts at a break, then treat it as open
            chain = chain[cuts[0]:] + chain[: cuts[0]]
            cuts = [(c - cuts[0]) % n for c in cuts]
            bounds = sorted(set(cuts)) + [n]
            open_start, open_end = True, True
        else:
            bounds = [0] + cuts + [n]
            open_start, open_end = tip_start, tip_end
        for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            seg = chain[a:b]
            break_start = j > 0 or open_start
            break_end = j < len(bounds) - 2 or open_end
            # interior breaks: a free force value on each side (half-hats), like an open end.
            # A one-element segment between two breaks gets none (one element cannot carry
            # two half-hats); its force stays zero.
            cut_start, cut_end = j > 0 or closed, j < len(bounds) - 2 or closed
            if len(seg) > 1 or not (cut_start and cut_end):
                if cut_start:
                    rows.append((seg[0],) * 3)
                if cut_end:
                    rows.append((seg[-1],) * 3)
            for m in _segment_middles(len(seg), from_end=break_end and not break_start):
                rows.append((seg[m - 1], seg[m], seg[m + 1]))
    return np.array(_cover_pinned_nodes(els, rows, is_break), dtype=int).reshape(-1, 3)


def _cover_pinned_nodes(els, rows, is_break):
    """Add a node hat [a, a, b] at an interior node (two force elements, not a break, next to a break or on a
    closed loop) where no patch is non-zero: the stride-2 trapezoids leave one in a segment between two breaks with an even number of
    elements, and in a closed loop with an odd number. A trapezoid is non-zero at the nodes of its middle
    element, a half-hat at its free node. The hat is collocated at the centre of whichever of a, b is no
    patch's centre. Without it the force is pinned to zero there (PinnedForceWarning), which costs a few per
    cent elastically and, in a viscoelastic operator, breaks a plate's long-time support."""
    def nodes(e):
        return ((float(els.x1[e]), float(els.y1[e])), (float(els.x2[e]), float(els.y2[e])))
    at = {}
    for e in range(len(els.x_centers)):
        for q in nodes(e):
            at.setdefault(q, []).append(e)
    covered = set()
    for a, b, c in rows:
        if a == b == c:
            na = nodes(a)
            covered.update(q for q in na if len(at[q]) == 1 or is_break(*q))
        else:
            covered.update(nodes(b))
    centres = {int(r[1]) for r in rows}
    out = [tuple(int(v) for v in r) for r in rows]
    closed_els = {int(e) for chain, closed in _chains(els) if closed for e in chain}

    def other(e, q):
        n1, n2 = nodes(e)
        return n2 if n1 == q else n1
    for q, es in at.items():
        if len(es) != 2 or q in covered or is_break(*q):
            continue
        a, b = es
        # as `_warn_pinned_force_nodes`: next to a break, or on a closed loop. Next to a tapered chain tip the
        # zero is intended (and a hat there destabilizes a truncated viscous plate)
        if not (is_break(*other(a, q)) or is_break(*other(b, q)) or (a in closed_els and b in closed_els)):
            continue
        if a in centres and b in centres:
            continue  # nothing free to collocate at: stays pinned (PinnedForceWarning)
        if a in centres:
            a, b = b, a
        out.append((a, a, b))
        centres.add(a)
    return out


def force_open_ends(els, labels, bc_type=None, tol=1e-9):
    """End points of force-element chains (a node used by one force element only) that lie
    on a free-surface element: a slip element with a traction condition ("t" or "t_local"),
    at its end or inside it. (k, 2) points.

    Used by the optional trapezoid force basis (force hats are free at every chain end): there
    the trapezoid layout is open, a free force value instead of tapering to zero, because
    the interface reaches the free surface with non-zero force density. Only this case is
    open:

    - a chain that ends on a prescribed-slip fault ("s" elements only), e.g. a layer offset
      across a fault, keeps the ordinary tapered tip;
    - a fault that cuts through an interface (the chain passes through the fault) is a
      crossing (`fault_crossings`, `TrapezoidCrossingWarning`), not an open end.

    A node shared by the free surface and a fault (e.g. a fault on a contact, breaking the
    surface) is open, since the free surface touches it. Without bc_type (a kernel-only
    mesh) there are no open ends. The slip elements are unaffected: their topology is that
    of the slip elements alone."""
    labels = np.asarray(labels).astype(str)
    f = np.flatnonzero(labels == "f")
    if bc_type is None:
        return np.zeros((0, 2))
    bc = np.asarray(bc_type).astype(str)
    bc = bc[:, None] if bc.ndim == 1 else bc
    traction = np.isin(bc, ("t", "t_local")).any(axis=1)
    s = np.flatnonzero((labels == "s") & traction)
    if len(f) == 0 or len(s) == 0:
        return np.zeros((0, 2))
    ends = np.r_[np.c_[els.x1[f], els.y1[f]], np.c_[els.x2[f], els.y2[f]]].astype(float)
    pts, counts = np.unique(ends, axis=0, return_counts=True)
    pts = pts[counts == 1]
    if len(pts) == 0:
        return np.zeros((0, 2))
    ax, ay = np.asarray(els.x1)[s], np.asarray(els.y1)[s]
    dx, dy = np.asarray(els.x2)[s] - ax, np.asarray(els.y2)[s] - ay
    L2 = dx**2 + dy**2
    t = np.clip(((pts[:, :1] - ax) * dx + (pts[:, 1:] - ay) * dy) / L2, 0.0, 1.0)
    d = np.hypot(pts[:, :1] - ax - t * dx, pts[:, 1:] - ay - t * dy)
    return pts[(d < tol * np.sqrt(L2)).any(axis=1)]


def _on_slip(pts, els, s, tol):
    """Boolean per point: lies on one of the slip elements s (within tol x its length)."""
    if len(pts) == 0 or len(s) == 0:
        return np.zeros(len(pts), dtype=bool)
    ax, ay = np.asarray(els.x1)[s], np.asarray(els.y1)[s]
    dx, dy = np.asarray(els.x2)[s] - ax, np.asarray(els.y2)[s] - ay
    L2 = dx**2 + dy**2
    t = np.clip(((pts[:, :1] - ax) * dx + (pts[:, 1:] - ay) * dy) / L2, 0.0, 1.0)
    d = np.hypot(pts[:, :1] - ax - t * dx, pts[:, 1:] - ay - t * dy)
    return (d < tol * np.sqrt(L2)).any(axis=1)


def coincident_force_elements(els, labels, tol=1e-9):
    """Force elements that lie on slip elements (their centre and both end points are on
    slip elements): the slip and force meshes overlap there, e.g. a fault or a crack on a
    material interface. Returns global element indices."""
    labels = np.asarray(labels).astype(str)
    f, s = np.flatnonzero(labels == "f"), np.flatnonzero(labels == "s")
    if len(f) == 0 or len(s) == 0:
        return np.zeros(0, dtype=int)
    on = np.ones(len(f), dtype=bool)
    for px, py in ((els.x1, els.y1), (els.x2, els.y2), (els.x_centers, els.y_centers)):
        on &= _on_slip(np.c_[np.asarray(px)[f], np.asarray(py)[f]].astype(float), els, s, tol)
    return f[on]


def fault_crossings(els, labels, tol=1e-9):
    """Nodes of force-element chains that lie on a slip element, excluding nodes inside a
    stretch where the slip and force meshes overlap: (k, 2) points.

    These are where the force density changes regime and the trapezoid stride should
    restart (`TrapezoidCrossingWarning`):

    - a fault crossing an interface (neither neighbouring force element on the fault);
    - the end of an overlap (one neighbouring force element on slip elements, the other
      not), e.g. a crack tip on an interface or the bottom of a fault on a contact.

    Nodes with all neighbouring force elements on slip elements (inside an overlap) and
    force-chain ends (see `force_open_ends`) are not included."""
    labels = np.asarray(labels).astype(str)
    f, s = np.flatnonzero(labels == "f"), np.flatnonzero(labels == "s")
    if len(f) == 0 or len(s) == 0:
        return np.zeros((0, 2))
    coincident = set(coincident_force_elements(els, labels, tol).tolist())
    at = {}
    for e in f:
        for p in ((float(els.x1[e]), float(els.y1[e])), (float(els.x2[e]), float(els.y2[e]))):
            at.setdefault(p, []).append(int(e))
    pts = np.array([p for p, es in at.items() if len(es) == 2], dtype=float).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2))
    on = _on_slip(pts, els, s, tol)
    keep = [i for i, p in enumerate(map(tuple, pts))
            if on[i] and not all(e in coincident for e in at[p])]
    return pts[keep]


def _check_trapezoid_overlap(conn):
    """Neighbouring trapezoids may share at most one element.

    A trapezoid is a linear-force basis spread over 3 elements (unit force on its
    middle element), so neighbouring patches share one element: [0, 1, 2],
    [2, 3, 4], ... (hats, in contrast, share two). Patches sharing two elements
    create an alternating combination with zero force density at every
    collocation centre, which the collocation rows cannot control.
    """
    members = {}
    for p, row in enumerate(conn):
        for e in set(int(v) for v in row):
            members.setdefault(e, []).append(p)
    shared = {}
    for e, ps in members.items():
        for i, a in enumerate(ps):
            for b in ps[i + 1 :]:
                shared.setdefault((a, b), []).append(e)
    bad = {k: v for k, v in shared.items() if len(v) > 1}
    if bad:
        (a, b), elems = next(iter(bad.items()))
        raise ValueError(
            f"trapezoid patches {a} {conn[a].tolist()} and {b} {conn[b].tolist()} share elements "
            f"{sorted(elems)}; neighbouring trapezoids may share at most one element "
            "(e.g. [0, 1, 2], [2, 3, 4], ...)"
        )


def _shared_point(els, a, b):
    """The end point shared by elements a and b: ((x, y), ramp index in a, ramp index in b).
    Ramp 0 is 1 at an element's end node (x2, y2), ramp 1 at its start node (x1, y1)."""
    pa = (((float(els.x1[a]), float(els.y1[a])), 1), ((float(els.x2[a]), float(els.y2[a])), 0))
    pb = (((float(els.x1[b]), float(els.y1[b])), 1), ((float(els.x2[b]), float(els.y2[b])), 0))
    for p, ra in pa:
        for q, rb in pb:
            if p == q:
                return p, ra, rb
    raise ValueError(f"elements {a} and {b} share no end point")


def patch_elements(els, basis, connectivity=None, kind="slip"):
    """Element at the centre of each patch: the middle element of each connectivity
    row; by default every non-tip element for slip hats (one-ring), every element for force hats, and every other
    element along each chain for trapezoids (`trapezoid_connectivity`)."""
    if kind == "force" and basis == "hat":
        return np.arange(len(els.x_centers))
    if connectivity is not None:
        return _check_connectivity(connectivity, len(els.x_centers))[:, 1]
    if basis == "hat":
        return hat_elements(els)
    return trapezoid_connectivity(els)[:, 1]


def trapezoid_coefficients(els, connectivity=None, *, geometry, breaks=None, tol=1e-9):
    """Transform from linear-force element DOFs to trapezoid patches (one per row of
    connectivity; connectivity=None: `trapezoid_connectivity`, every other element).

    Each trapezoid has unit force (t or n in plane strain, local frame of the middle
    element) at both nodes of its middle element, zero force at the two open ends
    of the patch, and continuous force (global frame) at the two internal nodes.
    A row [a, a, b] is a node hat: unit force at the node elements a and b share, zero at their other
    nodes, collocated at a's centre (`trapezoid_connectivity` adds one where the trapezoids would leave
    an interior node uncovered).
    A row [e, e, e] is an open-end patch: a half-hat on element e alone, unit force
    at e's free node and zero at its other node, collocated at e's centre. The free
    node is the one that is a chain tip (no other force element uses it) or lies on
    one of `breaks` (`Mesh.trapezoid_restart_points`: fault crossings, overlap ends,
    open ends); exactly one of e's nodes must qualify. It gives the force a free value
    where tapering to zero would be wrong: a chain end that touches slip elements
    (`Mesh.force_open_ends`), or either side of a fault crossing, where the force
    density jumps. The neighbouring trapezoid keeps its usual zero at that node.
    Returns (2 n_els, n_patches) in antiplane and
    (2 n_els, 2, n_patches, 2) [dof, direction_in, patch, direction_out] in plane strain.
    """
    if geometry not in _GEOMETRIES:
        raise ValueError(f"geometry must be one of {_GEOMETRIES}, got {geometry!r}")
    if connectivity is None:
        connectivity = trapezoid_connectivity(els)
    conn = _check_connectivity(connectivity, len(els.x_centers))
    _check_trapezoid_overlap(conn)
    n_els, n_p = len(els.x_centers), len(conn)
    pe = 1 if geometry == "antiplane" else 2
    n_unknowns = 6 * pe

    def frow(n3):  # label_nodes node 3 e + k (k = 0 start, 2 end) -> force node 2 e + k // 2
        e, k = divmod(int(n3), 3)
        return 2 * e + k // 2

    use = {}
    for e in range(n_els):
        for pt in ((float(els.x1[e]), float(els.y1[e])), (float(els.x2[e]), float(els.y2[e]))):
            use[pt] = use.get(pt, 0) + 1

    breaks = np.zeros((0, 2)) if breaks is None else np.asarray(breaks, float).reshape(-1, 2)
    L_max = 2 * np.max(np.asarray(els.half_lengths)) if n_els else 1.0

    def free(x, y):
        return use[(float(x), float(y))] == 1 or (
            len(breaks) > 0 and np.hypot(breaks[:, 0] - x, breaks[:, 1] - y).min() < tol * L_max)

    T = np.zeros((n_els * 2, pe, n_p, pe))
    for p in range(n_p):
        if conn[p, 0] == conn[p, 1] != conn[p, 2]:  # node hat: unit force at the node a and b share
            a, b = int(conn[p, 0]), int(conn[p, 2])
            ends_a = ((float(els.x1[a]), float(els.y1[a])), (float(els.x2[a]), float(els.y2[a])))
            ends_b = ((float(els.x1[b]), float(els.y1[b])), (float(els.x2[b]), float(els.y2[b])))
            shared = [q for q in ends_a if q in ends_b]
            if len(shared) != 1:
                raise ValueError(f"node hat [{a}, {a}, {b}]: elements {a} and {b} must share exactly one node")
            ka = 0 if shared[0] == ends_a[1] else 1  # ramp 0 is 1 at the end node (x2, y2)
            kb = 0 if shared[0] == ends_b[1] else 1
            T[2 * a + ka, :, p, :] = np.eye(pe)  # local frame of a
            if pe == 1:
                T[2 * b + kb, :, p, :] = 1.0
            else:  # the same global force, in the local frame of b
                T[2 * b + kb, :, p, :] = np.asarray(els.rot_mats[b]).T @ np.asarray(els.rot_mats[a])
            continue
        if conn[p, 0] == conn[p, 1] == conn[p, 2]:  # open-end patch: half-hat at the free node
            e = int(conn[p, 0])
            start_tip, end_tip = free(els.x1[e], els.y1[e]), free(els.x2[e], els.y2[e])
            if start_tip == end_tip:
                raise ValueError(f"open-end patch [{e}, {e}, {e}]: exactly one node of element {e} must be a "
                                 "chain tip or a break point (fault crossing, open end)")
            # ramp 0 is 1 at the element's end node (x2, y2), ramp 1 at its start node (x1, y1);
            # unit force along each local direction of e (element coefficients are in e's frame)
            k = 1 if start_tip else 0
            T[2 * e + k, :, p, :] = np.eye(pe)
            continue
        sub = _subset_els(els, conn[p])
        index_open, index_overlap, _ = _core.label_nodes(sub, verbose=False)
        m_glob = force_node_matrix(sub, geometry=geometry, reference="global")
        m_loc = force_node_matrix(sub, geometry=geometry, reference="local")
        rows = [m_loc[pe * (2 + k) + c] for k in range(2) for c in range(pe)]  # middle element
        for node in index_open:
            n = frow(np.abs(node).item())
            rows += [m_glob[pe * n + c] for c in range(pe)]
        for a, b in index_overlap:
            if a != 0 and b != 0:
                sa, sb = np.sign(a), np.sign(b)
            elif a == 0:
                sa, sb = 1, -1
            else:
                sa, sb = -1, 1
            rows += [
                sa * m_glob[pe * frow(abs(a)) + c] + sb * m_glob[pe * frow(abs(b)) + c]
                for c in range(pe)
            ]
        A = np.array(rows)
        if A.shape != (n_unknowns, n_unknowns):
            raise ValueError(
                f"patch {p} ({conn[p].tolist()}) is not a chain of 3 connected elements"
            )
        rhs = np.zeros((n_unknowns, pe))
        for k in range(2):  # unit force along each local direction at both middle nodes
            rhs[pe * k : pe * (k + 1), :] = np.eye(pe)
        coefs = np.linalg.solve(A, rhs).reshape(3, 2, pe, pe)  # (element, ramp, l_in, m_out)
        for local, e in enumerate(conn[p]):
            T[2 * e : 2 * e + 2, :, p, :] = coefs[local]
    return T[:, 0, :, 0] if geometry == "antiplane" else T


def basis_transform(els, *, kind, basis, geometry, connectivity=None, breaks=None, taper_tips=False,
                    gradient_frame=None, global_points=None):
    """Transform T from element-basis DOFs to the requested basis (see notes/tasks.md 7.2). Force hats act on the
    quadratic-force element DOFs (`force_hats.force_hat_coefficients`, breaks: where a chain is cut, e.g. fault
    crossings); the other force bases on the linear ramps."""
    n_els = len(els.x_centers)
    n_nodes = _element_nodes(kind, basis)
    if _is_element_basis(kind, basis):
        return _per_element_transform(n_els, n_nodes, np.eye(n_nodes), geometry)
    if basis == "constant":
        return _per_element_transform(n_els, n_nodes, np.ones(n_nodes), geometry)
    if kind == "force" and basis == "hat":
        if connectivity is not None:
            raise ValueError("force hats follow the mesh topology (one per force element); they take no connectivity")
        from .force_hats import chain_tips, force_hat_coefficients
        tips = chain_tips(els)
        if taper_tips and len(tips):  # Mesh with conditions: taper the tips that are not break points (open ends)
            b = np.zeros((0, 2)) if breaks is None else np.asarray(breaks, float).reshape(-1, 2)
            L = 2 * float(np.max(np.asarray(els.half_lengths)))
            keep = [len(b) == 0 or np.hypot(b[:, 0] - x, b[:, 1] - y).min() >= 1e-9 * L for x, y in tips]
            tapered = tips[np.asarray(keep, bool)]
        else:
            tapered = None
        return force_hat_coefficients(els, geometry=geometry, breaks=breaks, tapered=tapered)
    if basis == "hat":
        return hat_coefficients(els, connectivity, geometry=geometry, gradient_frame=gradient_frame,
                                global_points=global_points)
    return trapezoid_coefficients(els, connectivity, geometry=geometry, breaks=breaks)


_SPARSE_TRANSFORM_DENSITY = 0.05  # below this fill a basis transform is applied as a sparse matrix


def _sparse_transform(T, geometry):
    """T as a scipy CSC matrix (element coefficients x basis coefficients, directions interleaved in plane
    strain), or None when it is too full for a sparse product to pay (hats and trapezoids are 0.3-1 % full)."""
    T2 = T if geometry == "antiplane" else T.reshape(T.shape[0] * T.shape[1], -1)
    if T2.size == 0 or np.count_nonzero(T2) > _SPARSE_TRANSFORM_DENSITY * T2.size:
        return None
    from scipy import sparse
    return sparse.csr_matrix(T2)


def _apply_transform(U, S, T, geometry, Ts=None):
    """Contract the source axis (and direction) of U, S with T (via BLAS), or with its sparse copy Ts
    (`_sparse_transform`) when given: the same sums over the nonzero entries only."""
    if Ts is not None:
        out = []
        for K in (U, S):
            if geometry == "antiplane":  # osc,sb->obc
                o, s_, c = K.shape
                K2 = np.ascontiguousarray(K.transpose(0, 2, 1)).reshape(o * c, s_)
                out.append(np.asarray(Ts.T @ K2.T).T.reshape(o, c, -1).transpose(0, 2, 1))
            else:  # oscl,slbm->obcm
                o, s_, c, l_ = K.shape
                K2 = np.ascontiguousarray(K.transpose(0, 2, 1, 3)).reshape(o * c, s_ * l_)
                out.append(np.asarray(Ts.T @ K2.T).T.reshape(o, c, -1, T.shape[3]).transpose(0, 2, 1, 3))
        return tuple(out)
    if geometry == "antiplane":  # osc,sb->obc
        return tuple(np.tensordot(K, T, axes=([1], [0])).transpose(0, 2, 1) for K in (U, S))
    # oscl,slbm->obcm
    return tuple(np.tensordot(K, T, axes=([1, 3], [0, 1])).transpose(0, 2, 1, 3) for K in (U, S))


# ----------------------------------------------------------------------------
# level 3: node operators, continuity rows, tractions, values along elements
#
# Column convention (same as the kernels): element-basis coefficient j =
# n_nodes * element + node; in plane strain each j has a direction l in (t, n)
# and the flattened column is 2 j + l (interleaved [t0, n0, t1, n1, ...]).
# ----------------------------------------------------------------------------

_FIELD_CHUNK_BYTES = 256e6  # kernel memory per chunk of observation points in `evaluate_fields`

_FORCE_AT_NODES = np.array([[0.0, 1.0], [1.0, 0.0]])  # rows: start, end node; cols: ramp 0, 1


def _unit_vectors(els, e):
    """[[x_shear, x_normal], [y_shear, y_normal]]: local (t, n) -> global (x, y)."""
    return np.array(
        [[els.x_shears[e], els.x_normals[e]], [els.y_shears[e], els.y_normals[e]]]
    )


def _node_blocks(els, per_element, geometry, reference):
    """Per-element node blocks (n_els, rows, cols) from per-element (rows=nodes, cols=basis) blocks; in plane
    strain each is the Kronecker product with the element's unit vectors (reference="global") or the identity
    ("local"). The node matrix is block diagonal with these blocks (`_node_matrix`)."""
    n_els = len(els.x_centers)
    blocks = [per_element(e) for e in range(n_els)]
    if geometry == "antiplane":
        return np.array(blocks, float)
    if reference not in ("global", "local"):
        raise ValueError(f"reference must be 'global' or 'local', got {reference!r}")
    eye = np.eye(2)
    return np.array([np.kron(B, _unit_vectors(els, e) if reference == "global" else eye)
                     for e, B in enumerate(blocks)], float)


def _node_matrix(els, per_element, geometry, reference):
    """Assemble block-diagonal node matrices from per-element (rows=nodes, cols=basis) blocks."""
    Bk = _node_blocks(els, per_element, geometry, reference)
    n_els, n_rows, n_cols = Bk.shape
    M = np.zeros((n_els * n_rows, n_els * n_cols))
    for e in range(n_els):
        M[e * n_rows : (e + 1) * n_rows, e * n_cols : (e + 1) * n_cols] = Bk[e]
    return M


def _slip_at_nodes(els, e, grad=False):
    """Slip (or its gradient d/ds) at the 3 nodes s = -w, 0, w of element e per quadratic coefficient."""
    w = els.half_lengths[e]
    f = _core.slipgradient_functions if grad else _core.slip_functions
    return f(np.array([-w, 0.0, w]), w)


def slip_node_matrices(els, *, geometry, reference="global"):
    """Slip and slip gradient (d/ds along each element) at the 3 nodes of every element.

    Rows: node 3 e + k (k = 0, 1, 2 at s = -w, 0, w); in plane strain each row has a
    component c (x, y if reference="global"; t, n if "local") at row 2 (3 e + k) + c.
    Columns: quadratic-slip coefficients in the kernel convention (interleaved in
    plane strain).
    """
    return (
        _node_matrix(els, lambda e: _slip_at_nodes(els, e), geometry, reference),
        _node_matrix(els, lambda e: _slip_at_nodes(els, e, grad=True), geometry, reference),
    )


def force_node_matrix(els, *, geometry, reference="global"):
    """Force at the 2 end nodes of every element (row 2 e + k, k = 0 start, 1 end).

    Columns: linear-force coefficients (ramp 0 = (w+s)/2w, ramp 1 = (w-s)/2w),
    interleaved in plane strain; rows as in `slip_node_matrices`.
    """
    return _node_matrix(els, lambda e: _FORCE_AT_NODES, geometry, reference)


COLLINEAR_ANGLE = np.deg2rad(10.0)  # junction rows: below this deviation from straight, a pair of branches blends in
# the not-a-knot row (notes/curved_faults_theory.md C.8)


def _junction_pair(els, nodes):
    """The most nearly collinear pair (i, j) of a junction's three elements (indices into `nodes`) and the weight
    w = min(1, deviation from straight / COLLINEAR_ANGLE) of the strict stretch row against the not-a-knot row."""
    t = np.array([[els.x_shears[n // 3], els.y_shears[n // 3]] for n in nodes])
    i, j = max(((0, 1), (0, 2), (1, 2)), key=lambda p: abs(t[p[0]] @ t[p[1]]))
    dev = np.arccos(min(1.0, abs(float(t[i] @ t[j]))))  # 0 when collinear
    return i, j, min(1.0, dev / COLLINEAR_ANGLE)


def _blended_junctions(els, gradient_frame, global_points):
    """Junctions whose rows use the not-a-knot blend (w < 1): list of (i, j, k) element indices, (i, j) the
    collinear pair and k the third branch (plane strain)."""
    out = []
    for ids in _core.label_nodes(els, verbose=False)[2]:
        nodes = np.abs(np.asarray(ids))
        if not _local_gradient_nodes(els, [nodes[0]], gradient_frame, global_points)[0]:
            continue
        i, j, w = _junction_pair(els, nodes)
        if w < 1.0:
            k = ({0, 1, 2} - {i, j}).pop()
            out.append((int(nodes[i]) // 3, int(nodes[j]) // 3, int(nodes[k]) // 3))
    return out


def _junction_rows(els, nodes, signs, M_val_local, M_grad_local, row, blend=True, M_val_global=None):
    """The 4 slip-gradient rows of a junction of three prescribed-slip branches (notes/curved_faults_theory.md C.8).

    A regular field near the junction has a gradient jump D_i = g_i (x) t_i + a_i (x) n_i on each branch, a stress
    jump s_i t_i (x) t_i (traction continuity) and sum_i sg_i D_i = 0 (the jumps close). With g_i the slip gradient
    in branch i's frame: g_i . n_i = d_omega_i and g_i . t_i = s_i (1 - nu) / 2 mu, so
    - rotation (1 row): sum_i sg_i g_i . n_i = 0;
    - stretch (3 rows, no material constant): sum_i sg_i (g_i . t_i) t_i (x) t_i = 0.
    For three non-collinear branches the stretch rows say g_i . t_i = 0 on every branch. When two branches are
    collinear (a splay off a straight fault) they have rank 2: the free direction is an along-fault stress jump
    s across the straight fault, which a regular field may have. The two strong directions (SVD) are kept; the
    weak one is blended with the not-a-knot row of the straight pair (equal second derivative of the tangential
    slip, times the mean length) by w = min(1, deviation / COLLINEAR_ANGLE): continuous in the angle, the former
    rows' solution set for w = 1, rigid blocks and the s-mode exact at every w. blend=False keeps w = 1 (the strict rows). The not-a-knot row reads whole elements, so a slip hat
    that touches one element of the pair is built on a support extended to the whole junction (`_ring_hat`)."""
    t = np.array([[els.x_shears[n // 3], els.y_shears[n // 3]] for n in nodes])
    m = np.array([sg * np.array([tx * tx, ty * ty, np.sqrt(2) * tx * ty]) for sg, (tx, ty) in zip(signs, t)]).T
    _, sv, vt = np.linalg.svd(m)
    stretch = [row(M_grad_local, n, 0) for n in nodes]  # g_i . t_i
    out = [sum(vt[k, i] * stretch[i] for i in range(3)) for k in range(2)]
    i, j, w = _junction_pair(els, nodes)
    w = w if blend else 1.0
    # v3 has no sign of its own (SVD), and label_nodes may flip every sg between a mesh and a hat's sub-mesh,
    # which leaves v3 as a vector unchanged: fix its sign by the pair, so the blend is the same row everywhere
    v3 = vt[2] * (1.0 if (vt[2, i] if abs(vt[2, i]) > 1e-12 else vt[2, j]) >= 0 else -1.0)
    weak = sum(v3[k] * stretch[k] for k in range(3))
    if w < 1.0:
        hl = np.asarray(els.half_lengths, float)

        def second(n):  # d2 S_t / ds2 on the element of node n (quadratic: from its three node values)
            e = n // 3
            return (row(M_val_local, 3 * e, 0) - 2 * row(M_val_local, 3 * e + 1, 0)
                    + row(M_val_local, 3 * e + 2, 0)) / hl[e] ** 2
        h = hl[nodes[i] // 3] + hl[nodes[j] // 3]  # mean length of the pair
        knot = h * (second(nodes[i]) - second(nodes[j]))
        rotation = sum(sg * row(M_grad_local, n, 1) for sg, n in zip(signs, nodes))
        # a plain sum w a + (1 - w) b of two rows vanishes, at some w, on any mode where a and b have opposite signs
        # (a singular system: measured near 6 degrees). The mode that matters is the junction's own free mode: the
        # three junction elements with their far ends clamped and every other junction row imposed (1-dimensional).
        # Both rows are scaled to +1 on it, so the blend is 1 there for every w.
        els_j = [n // 3 for n in nodes]
        cols = np.concatenate([np.arange(6 * e, 6 * e + 6) for e in els_j])
        far = [3 * (n // 3) + (2 - n % 3) for n in nodes]  # the other end node of each junction element
        local_rows = ([row(M_val_local, f, c) for f in far for c in range(2)]
                      + [row(M_grad_local, f, c) for f in far for c in range(2)]
                      + [sum(sg * row(M_val_global, n, c) for sg, n in zip(signs, nodes)) for c in range(2)]
                      + out + [rotation])
        q = np.linalg.svd(np.array(local_rows)[:, cols])[2][-1]
        a, b = float(weak[cols] @ q), float(knot[cols] @ q)
        if abs(a) > 1e-12 and abs(b) > 1e-12:
            weak = w * weak / a + (1.0 - w) * knot / b
        else:  # one of them does not see the mode: no cancellation is possible
            weak = w * weak + (1.0 - w) * knot
        out.append(weak)
        out.append(rotation)
        return out
    out.append(weak)
    out.append(sum(sg * row(M_grad_local, n, 1) for sg, n in zip(signs, nodes)))  # rotation
    return out


def continuity_rows(els, *, kind, geometry, gradient_frame=None, global_points=None, junction_blend=True):
    """Continuity rows A (A c = 0) for element-basis coefficients of one source type.

    kind="slip" (quadratic): open nodes (fault tips) are clamped: slip = 0 and
    slip gradient = 0; overlapping nodes: slip and slip-gradient continuity;
    triple junctions: slip kinematics and slip-gradient (Jacobian) conditions.
    An element with an open node is a taper (tip) element and should get no
    boundary-condition row (see `tip_elements`). kind="force" (linear): open nodes:
    force = 0; overlapping nodes: force continuity; triple junctions are an
    error. Force is solved with trapezoids only; the force rows serve to check
    that trapezoids are continuous (A T = 0). Returns (A, info) where info
    holds per-row arrays: node_type, quantity, node (label_nodes index), x, y.

    Frames (plane strain): slip values, open-node rows and triple-junction rows act on global (x, y)
    quantities. gradient_frame (None: DEFAULT_SLIP_GRADIENT_FRAME, "auto") sets the frame of the slip-gradient
    rows at overlapping (two-element) nodes: "local", continuity of d/ds of each element's own (t, n)
    components, which every rigid motion of a polygon satisfies (on a circle, uniform tangential slip is then an
    exact rigid rotation); "global", continuity of d/ds of the (x, y) components, which excludes rigid
    rotations of a curved polygon and leaves a first-order shear error on curved faults; "auto", local except at
    `global_points` ((k, 2); default none; a Mesh passes `slip_gradient_global_points`, the nodes of solved-slip
    elements), which keep the global rows (notes/curved_faults_theory.md). The frames agree on straight runs.
    """
    index_open, index_overlap, index_triple = _core.label_nodes(els, verbose=False)
    pe = 1 if geometry == "antiplane" else 2  # components per node
    global_points = _as_point_set(global_points)
    if kind == "slip":
        M_val, M_grad = slip_node_matrices(els, geometry=geometry)
        _check_gradient_frame(gradient_frame)
        M_val_local, M_grad_local = (slip_node_matrices(els, geometry=geometry, reference="local")
                                     if geometry != "antiplane" else (M_val, M_grad))

        def row(M, node3, c):  # node3 = 3 e + k in label_nodes numbering
            return M[pe * node3 + c]

        quantities = (("slip", M_val), ("gradient", M_grad))
    elif kind == "force":
        if index_triple:
            raise ValueError("force elements cannot form triple junctions")
        M_val = force_node_matrix(els, geometry=geometry)

        def row(M, node3, c):  # label_nodes uses 3 e (start) and 3 e + 2 (end)
            e, k = divmod(int(node3), 3)
            return M[pe * (2 * e + (k // 2)) + c]

        quantities = (("force", M_val),)
    else:
        raise ValueError(f"kind must be 'slip' or 'force', got {kind!r}")

    rows, node_type, quantity, node_id = [], [], [], []

    def add(r, t, q, n):
        rows.append(r)
        node_type.append(t)
        quantity.append(q)
        node_id.append(int(n))

    for node in index_open:  # slip: clamped (value and gradient); force: value
        n = int(np.abs(node).item())
        for q, M in quantities:
            for c in range(pe):
                add(row(M, n, c), "open", q, n)

    local = (_local_gradient_nodes(els, [abs(a) for a, _ in index_overlap], gradient_frame, global_points)
             if kind == "slip" and len(index_overlap) else np.zeros(len(index_overlap), bool))
    for i, (a, b) in enumerate(index_overlap):
        if a != 0 and b != 0:
            sa, sb = np.sign(a), np.sign(b)
        elif a == 0:
            sa, sb = 1, -1
        else:
            sa, sb = -1, 1
        for q, M in quantities:
            if q == "gradient" and local[i]:
                M = M_grad_local
            for c in range(pe):
                add(sa * row(M, abs(a), c) + sb * row(M, abs(b), c), "overlap", q, abs(a))

    for ids in index_triple:  # slip only
        ids = np.asarray(ids)
        signs = np.where(ids < 0, -1.0, 1.0)
        nodes = np.abs(ids)
        for c in range(pe):
            add(sum(sg * row(M_val, n, c) for sg, n in zip(signs, nodes)), "triple", "slip", nodes[0])
        if pe == 2 and _local_gradient_nodes(els, [nodes[0]], gradient_frame, global_points)[0]:
            for r_ in _junction_rows(els, nodes, signs, M_val_local, M_grad_local, row, junction_blend, M_val):
                add(r_, "triple", "gradient", nodes[0])
            continue
        # slip gradient along each element, projected on the x and y axes (Jacobian form)
        shear = np.array([[els.x_shears[n // 3], els.y_shears[n // 3]] for n in nodes])
        for c in range(pe):
            for axis in range(2):
                add(
                    sum(sg * row(M_grad, n, c) * shear[i, axis] for i, (sg, n) in enumerate(zip(signs, nodes))),
                    "triple", "gradient", nodes[0],
                )

    n_cols = M_val.shape[1]
    A = np.array(rows) if rows else np.zeros((0, n_cols))
    node_id = np.array(node_id, dtype=int)
    e, k = node_id // 3, node_id % 3
    s_node = np.where(k == 0, -1.0, np.where(k == 2, 1.0, 0.0))
    R = np.asarray(els.rot_mats)
    hl = np.asarray(els.half_lengths)
    x = np.asarray(els.x_centers)[e] + R[e, 0, 0] * s_node * hl[e] if len(e) else np.zeros(0)
    y = np.asarray(els.y_centers)[e] + R[e, 1, 0] * s_node * hl[e] if len(e) else np.zeros(0)
    info = {
        "node_type": np.array(node_type, dtype=object),
        "quantity": np.array(quantity, dtype=object),
        "node": node_id,
        "x": x,
        "y": y,
    }
    return A, info


def tip_elements(els):
    """Indices of elements with an open end node (fault tips).

    With clamped tips (slip and slip gradient = 0 at open nodes, notes/tasks.md 7.4) a
    tip element is a taper element: it gets no boundary-condition row. An element
    with both end nodes open cannot be represented and raises ValueError.
    """
    index_open, _, _ = _core.label_nodes(els, verbose=False)
    elements = np.array([int(np.abs(n).item()) // 3 for n in index_open], dtype=int)
    tips, counts = np.unique(elements, return_counts=True)
    both = tips[counts > 1]
    if both.size:
        raise ValueError(
            f"element(s) {both.tolist()} have both end nodes open; a clamped-tip slip "
            "element needs at least one connected neighbour"
        )
    return tips


def traction_kernels(S, nx, ny, sx=None, sy=None):
    """Traction kernels t = sigma . n from stress kernels S (get_kernels layout).

    nx, ny: unit normal at each observation point (length n_obs). Returns
    planestrain (n_obs, n_src, 2, 2) = [tx, ty] x [t, n] and antiplane
    (n_obs, n_src, 1). If the unit tangent (sx, sy) is given (plane strain),
    the traction is returned in that local frame: [t . s, t . n].
    """
    nx = np.asarray(nx, dtype=float).ravel()[:, None]
    ny = np.asarray(ny, dtype=float).ravel()[:, None]
    if S.ndim == 3:  # antiplane: [sxz, syz]
        return (S[:, :, 0] * nx + S[:, :, 1] * ny)[:, :, None]
    nx, ny = nx[..., None], ny[..., None]
    tx = S[:, :, 0] * nx + S[:, :, 2] * ny
    ty = S[:, :, 2] * nx + S[:, :, 1] * ny
    if sx is None:
        return np.stack((tx, ty), axis=2)
    sx = np.asarray(sx, dtype=float).ravel()[:, None, None]
    sy = np.asarray(sy, dtype=float).ravel()[:, None, None]
    return np.stack((tx * sx + ty * sy, tx * nx + ty * ny), axis=2)


def kernel_matrix(K):
    """Flatten a kernel array into a system-matrix block.

    planestrain (n_obs, n_src, n_comp, 2) -> (n_obs * n_comp, 2 * n_src): rows are
    observation-major then component; columns interleaved [t0, n0, t1, n1, ...].
    antiplane (n_obs, n_src, n_comp) -> (n_obs * n_comp, n_src).
    """
    K = np.asarray(K)
    if K.ndim == 3:
        return K.transpose(0, 2, 1).reshape(K.shape[0] * K.shape[2], K.shape[1])
    if K.ndim == 4:
        n_obs, n_src, n_comp, n_dir = K.shape
        return K.transpose(0, 2, 1, 3).reshape(n_obs * n_comp, n_src * n_dir)
    raise ValueError(f"expected a 3-D or 4-D kernel array, got shape {K.shape}")


def values_on_elements(els, coefs, *, kind, geometry, n_eval=10, frame="global"):
    """Slip or force along every element from element-basis coefficients.

    coefs: flattened coefficient vector in the kernel convention (quadratic
    slip or linear force). Evaluates at n_eval points per element (midpoints of
    n_eval equal sub-intervals). Returns x, y (n_els * n_eval,) and values:
    antiplane (n,) ; plane strain (n, 2) in global (x, y) or local (t, n) frame.
    """
    n_els = len(els.x_centers)
    pe = 1 if geometry == "antiplane" else 2
    n_nodes = np.asarray(coefs).size // max(1, n_els * pe)  # force: 2 (linear ramps) or 3 (quadratic node values)
    c = np.asarray(coefs, dtype=float).ravel().reshape(n_els, n_nodes, pe)
    t = (np.arange(n_eval) + 0.5) / n_eval * 2 - 1  # in (-1, 1), as s / w
    if kind == "slip":
        P = _core.slip_functions(t, 1.0)  # (n_eval, 3)
    elif n_nodes == 3:  # quadratic force: Lagrange at s = -w, 0, w
        P = np.stack((t * (t - 1) / 2, 1 - t * t, t * (t + 1) / 2), axis=1)
    else:
        P = np.stack(((1 + t) / 2, (1 - t) / 2), axis=1)  # ramps 0, 1
    vals = np.einsum("pk,ekc->epc", P, c)  # (n_els, n_eval, pe)
    R = np.asarray(els.rot_mats)
    x = (np.asarray(els.x_centers)[:, None] + R[:, 0, 0][:, None] * t * np.asarray(els.half_lengths)[:, None]).ravel()
    y = (np.asarray(els.y_centers)[:, None] + R[:, 1, 0][:, None] * t * np.asarray(els.half_lengths)[:, None]).ravel()
    if geometry == "antiplane":
        return x, y, vals.reshape(-1)
    if frame == "global":
        Uv = np.stack([_unit_vectors(els, e) for e in range(n_els)])  # (e, 2, 2)
        vals = np.einsum("ecl,epl->epc", Uv, vals)
    elif frame != "local":
        raise ValueError(f"frame must be 'global' or 'local', got {frame!r}")
    return x, y, vals.reshape(-1, 2)


# ----------------------------------------------------------------------------
# level 2: one source type
# ----------------------------------------------------------------------------


def _source_kernels(kind, x_obs, y_obs, els, geometry, mu, nu, basis, connectivity, use_numba,
                    transform=None, index=None, transform_sparse=None):
    _check_material(geometry, mu, nu)
    if basis not in _BASES[kind]:
        raise ValueError(f"basis {basis!r} is not available for {kind}; choose from {_BASES[kind]}")
    n_els = len(els.x_centers)
    if basis in _PATCH_BASES and connectivity is not None:  # None: one-ring patches
        connectivity = _check_connectivity(connectivity, n_els, kind)
    elif connectivity is not None:
        raise ValueError(f"connectivity is only used with patch bases, not {basis!r}")
    use_numba = _check_numba(use_numba)
    if use_numba and not _HAS_NUMBA_KERNEL[(geometry, kind)]:
        raise NotImplementedError(f"no numba kernel for {geometry} {kind}; use use_numba=False")

    if kind == "slip":
        element_kernels = element_kernels_slip
    elif basis in _QUADRATIC_FORCE:
        from .force_quadratic import element_kernels_force_quadratic as element_kernels
    else:
        element_kernels = element_kernels_force
    U, S = element_kernels(
        x_obs, y_obs, els, geometry=geometry, mu=mu, nu=nu, use_numba=use_numba
    )
    if not _is_element_basis(kind, basis):
        T = transform if transform is not None else basis_transform(
            els, kind=kind, basis=basis, geometry=geometry, connectivity=connectivity
        )
        U, S = _apply_transform(U, S, T, geometry, transform_sparse if transform is not None else None)

    n_nodes = _element_nodes(kind, basis)
    if _is_element_basis(kind, basis):
        index, node = np.repeat(np.arange(n_els), n_nodes), np.tile(np.arange(n_nodes), n_els)
    elif basis == "constant":
        index, node = np.arange(n_els), np.full(n_els, -1)
    elif index is not None:  # given by the caller
        node = np.full(len(index), -1)
    else:  # patch bases: connectivity row, or the element of a one-ring patch
        index = patch_elements(els, basis, connectivity, kind=kind)
        index = np.arange(len(index)) if connectivity is not None else index
        node = np.full(len(index), -1)

    disp_c, stress_c, dirs = _COMPONENTS[geometry]
    info = KernelInfo(
        geometry=geometry,
        basis={kind: basis},
        mu=mu,
        nu=nu if geometry == "planestrain" else None,
        backend="numba" if use_numba else "numpy",
        n_obs=U.shape[0],
        displacement_components=disp_c,
        stress_components=stress_c,
        directions=dirs,
        src_label=np.full(U.shape[1], kind[0]),
        src_index=index,
        src_node=node,
    )
    return U, S, info


def get_slip_kernels(
    x_obs, y_obs, els, *, geometry, mu, nu=None, basis="quadratic", connectivity=None,
    use_numba=None,
):
    """Displacement and stress kernels of slip sources on all elements of `els`.

    Most users should build a `Mesh` and call `get_kernels` instead.

    Parameters
    ----------
    x_obs, y_obs : array_like
        Observation coordinates (any shape; flattened).
    els : addict.Dict
        Standardized element geometry, all of them slip elements.
    geometry : {"antiplane", "planestrain"}
    mu : float
        Reference shear modulus.
    nu : float
        Poisson's ratio, uniform; required for plane strain, ignored in antiplane.
    basis : {"quadratic", "constant", "hat"}
        "quadratic": 3 nodes per element; "constant": 1 per element (derived from
        the quadratic one); "hat": 1 per 3-element patch in `connectivity`.
    connectivity : (n_patches, 3) int array
        Element indices of each patch; only for basis="hat".
    use_numba : bool or None
        None (default): the numba-jitted kernels when numba is installed (unless the
        environment variable BEMCS_NUMBA=0); False: plain numpy, same formulas. The
        first numba call compiles (a few seconds, cached on disk afterwards).

    Returns
    -------
    U, S, info : see `get_kernels`.

    Notes
    -----
    Singularity cancellation. Each element's stress is singular at its end
    points; with slip and slip gradient continuous across a node, the singular
    parts of neighbouring elements cancel exactly only if the elements are
    co-planar. At a kink or triple junction the mesh geometry is only C0, so a
    weak (logarithmic) stress singularity remains, with a strength set by the
    angle between the neighbouring elements (the discrete curvature). The
    kernels are evaluated relative to the nearest element end point, so in
    float64 the cancellation holds to about 1e-16 L/d at a distance d from a
    node (L = element length).

    Points on an element. Stresses (and, for slip, displacements) jump across
    an element. For an observation point on an element (local ``|y|`` within
    rounding, <= 1e-12 of the element scale) the plane-strain kernels return the
    average of the two sides. To evaluate one side, offset the point along the
    element normal explicitly.
    """
    return _source_kernels(
        "slip", x_obs, y_obs, els, geometry, mu, nu, basis, connectivity, use_numba
    )


def get_force_kernels(
    x_obs, y_obs, els, *, geometry, mu, nu=None, basis="hat", connectivity=None,
    use_numba=None,
):
    """Displacement and stress kernels of line-force sources on all elements of `els`.

    Most users should build a `Mesh` and call `get_kernels` instead.

    basis : {"hat", "quadratic", "linear", "constant", "trapezoid"}
        "hat" (the default): one quadratic hat per element, C1 piecewise-quadratic force along each chain with free
        ends (`force_hats`); "quadratic": 3 node values per element (x1, midpoint, x2; `force_quadratic`);
        "linear": 2 ramps per element, (w+s)/2w and (w-s)/2w; "constant": 1 per element (sum of the ramps);
        "trapezoid": 1 per 3-element patch in `connectivity`.

    Other parameters and returns are as in `get_slip_kernels`; `use_numba`
    works in both geometries.
    """
    return _source_kernels(
        "force", x_obs, y_obs, els, geometry, mu, nu, basis, connectivity, use_numba
    )


# ----------------------------------------------------------------------------
# level 1: mesh
# ----------------------------------------------------------------------------


@dataclass
class CoefficientLayout:
    """Meaning of every entry of a solution vector x (from `solve`) or of the source
    axis of the kernels, for a mesh and geometry.

    Order: slip block, then force block; within each, source coefficient
    (element or patch, then basis node), then direction ("t", "n" in plane
    strain, local frame; "z" in antiplane). Per-entry arrays (length n):
    kind ("slip"/"force"), basis, element (global index of the element, or of the
    centre element of a hat/trapezoid patch), node (basis node: 0, 1, 2 for
    quadratic slip at s = -2w/3, 0, +2w/3; 0, 1 for the linear-force ramps
    (w+s)/2w, (w-s)/2w; -1 for constant and patch bases), direction.
    """

    geometry: str
    basis: dict
    columns: dict
    kind: np.ndarray = field(repr=False)
    element: np.ndarray = field(repr=False)
    node: np.ndarray = field(repr=False)
    direction: np.ndarray = field(repr=False)

    @property
    def n(self):
        return len(self.kind)

    def split(self, x):
        """{"slip": (n_src_slip, n_dir), "force": (n_src_force, n_dir)} from a solution x."""
        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.n:
            raise ValueError(f"x has {x.size} entries, the layout has {self.n}")
        pe = 1 if self.geometry == "antiplane" else 2
        return {k: x[c].reshape(-1, pe) for k, c in self.columns.items()}

    def __str__(self):
        pe = 1 if self.geometry == "antiplane" else 2
        dirs = "z" if pe == 1 else "t, n (local)"
        lines = [f"CoefficientLayout: {self.geometry}, {self.n} coefficients (direction {dirs})"]
        for k, c in self.columns.items():
            b = self.basis[k]
            what = {
                "quadratic": "3 per element: slip at s = -2w/3, 0, +2w/3" if k == "slip"
                else "3 per element: force at x1, midpoint, x2",
                "constant": "1 per element: constant value",
                "linear": "2 per element: ramps (w+s)/2w, (w-s)/2w",
                "hat": "1 per hat: amplitude of the hat with unit slip at its element's centre "
                "(neighbouring hats also contribute there)" if k == "slip" else
                "1 per force element: amplitude of its quadratic hat, unit force at the element's centre "
                "(neighbouring hats also contribute there)",
                "trapezoid": "1 per trapezoid: force on its middle element (only that trapezoid covers it)",
            }[b]
            n_src = (c.stop - c.start) // pe
            lines.append(f"  x[{c.start}:{c.stop}] {k}, {b} basis, {n_src} source coefficients ({what})")
        return "\n".join(lines)



def hat_connectivity_issues(els, conn, index=None):
    """Problems with explicit slip-hat rows (`conn` in `els` indices, -1 padded), as messages.

    - a non-tip element that is the centre of no row: the slip space misses its hat;
    - a row centred on a tip element (tips get no hat: their slip tapers to zero);
    - a row whose elements are not the one-ring of its centre (`one_ring_support`), e.g. a
      3-element chain that runs through a triple junction without the third branch.

    `index` maps els indices to the caller's (global) element numbers in the messages."""
    index = np.arange(len(els.x_centers)) if index is None else np.asarray(index)
    at_point = _nodes_to_elements(els)
    tips = set(tip_elements(els).tolist())
    conn = np.asarray(conn)
    out = []
    missing = sorted(set(range(len(els.x_centers))) - tips - set(conn[:, 1].tolist()))
    if missing:
        out.append(f"no row is centred on element(s) {index[missing].tolist()} (their hats are missing, so the "
                   "slip space is too small)")
    for r, row in enumerate(conn):
        e = int(row[1])
        if e in tips:
            out.append(f"row {r} is centred on tip element {index[e]} (tips have no hat)")
            continue
        want = one_ring_support(els, e, at_point)
        if set(row[row >= 0].tolist()) != set(want):
            out.append(f"row {r} {index[row[row >= 0]].tolist()}: the hat of element {index[e]} must span its "
                       f"neighbours, e.g. {index[want].tolist()}")
    return out


def _merge_connectivity_bcs(conn, conn_bc, n_els, bc_type, bc_value, labels):
    """Element boundary conditions (bc_type, bc_value, labels) from connectivity rows with BC
    columns: each row's condition applies at its centre element e2. Elements in a row of kind
    k are labelled k. An element that is the centre of no row gets no condition row in
    `solve`; for bookkeeping (plots, open-end detection) it takes the type of a row it belongs
    to. Given bc_type / bc_value must agree with the rows at their centres."""
    row_label = np.full(n_els, "", dtype=object)
    for k, c in conn.items():
        if c is None:
            continue
        members = c[c >= 0]
        clash = (row_label[members] != "") & (row_label[members] != k[0])
        if clash.any():
            raise ValueError(f"element(s) {np.unique(members[clash]).tolist()} are in both slip and force rows")
        row_label[members] = k[0]
    new_type = np.full((n_els, 2), "", dtype=object)
    new_value = np.zeros((n_els, 2))
    for k, (t, v) in conn_bc.items():
        c = conn[k]
        new_type[c[:, 1]] = t
        new_value[c[:, 1]] = v
    for k, (t, v) in conn_bc.items():  # non-centre members: type of their row
        for r, row in enumerate(conn[k]):
            for g in row[row >= 0]:
                if new_type[g, 0] == "":
                    new_type[g] = t[r]
    has = new_type[:, 0] != ""
    if labels is not None:
        labels = np.full(n_els, labels[0]) if isinstance(labels, str) else np.asarray(labels).astype(str)
        # a force element in no trapezoid (e.g. at a chain end of a stride-2 layout) carries no force
        new_type[~has & (labels == "f")] = "h"
        has = new_type[:, 0] != ""
    elif bc_type is not None:
        labels = np.where(row_label != "", row_label, np.where((bc_type == "h").any(axis=1), "f", "s")).astype(str)
    else:
        labels = np.where(row_label != "", row_label, "s").astype(str)
    if bc_type is None:
        if not has.all():
            raise ValueError(
                f"element(s) {np.flatnonzero(~has)[:10].tolist()} are in no connectivity row with BC columns, "
                "so neither their source type nor their boundary condition is known. Add them to a "
                "connectivity file, give bc_type / bc_value for the whole mesh, or give labels (a `label` column "
                "of s/f in a mesh file; a force element in no trapezoid then carries no force)")
        return new_type.astype(str), new_value, labels
    centres = np.unique(np.concatenate([conn[k][:, 1] for k in conn_bc]))
    bad = centres[(bc_type[centres] != new_type[centres].astype(str)).any(axis=1)]
    if bc_value is not None:
        check = centres[(new_type[centres] != "h").all(axis=1)]
        bad = np.union1d(bad, check[~np.isclose(bc_value[check], new_value[check]).all(axis=1)])
    if len(bad):
        raise ValueError(
            f"element(s) {bad[:10].tolist()}: the boundary condition in the connectivity rows differs from "
            "bc_type / bc_value (give each condition in one place)")
    return bc_type, bc_value, labels


RHEOLOGY_KEYS = ("eta_minus", "eta_plus", "mu_K_minus", "mu_K_plus", "eta_K_minus", "eta_K_plus")
DENSITY_KEYS = ("rho_minus", "rho_plus")
_SIDES = ("minus", "plus")
# rheology models of the long-format table and the values each one uses (eta_M -> eta_<side>,
# mu_K -> mu_K_<side>, eta_K -> eta_K_<side> of the per-element arrays)
RHEOLOGY_MODELS = {"maxwell": ("eta_M",), "burgers": ("eta_M", "mu_K", "eta_K")}
_RHEOLOGY_VALUES = {"eta_M": "eta", "mu_K": "mu_K", "eta_K": "eta_K"}


def _read_side_table(table, what, n_els, columns):
    """A long-format property table (path, DataFrame or dict of columns) keyed to mesh rows:
    columns element, side and `columns`. Returns (DataFrame, element (int), side (0 minus / 1 plus),
    `where`, a function naming table rows in error messages)."""
    if isinstance(table, (str, os.PathLike)):
        name = os.fspath(table)
        d = pd.read_csv(table, skipinitialspace=True, float_precision="round_trip")

        def where(rows):  # file lines (the header is line 1)
            rows = np.asarray(rows)
            return f"{name}: line(s) {(rows[:10] + 2).tolist()}" + (" ..." if len(rows) > 10 else "")
    else:
        d = table.copy() if isinstance(table, pd.DataFrame) else pd.DataFrame(dict(table))
        d = d.reset_index(drop=True)

        def where(rows):
            rows = np.asarray(rows)
            return f"{what} table: row(s) {rows[:10].tolist()}" + (" ..." if len(rows) > 10 else "")
    d.columns = [str(c).strip() for c in d.columns]
    required = ("element", "side") + tuple(c for c in columns if c in ("model",))
    missing = [c for c in required if c not in d.columns]
    if missing:
        raise ValueError(f"{what} table: missing column(s) {missing} (columns: element, side, "
                         f"{', '.join(columns)})")
    unknown = sorted(set(d.columns) - {"element", "side", *columns})
    if unknown:
        raise ValueError(f"{what} table: unknown column(s) {unknown} (columns: element, side, "
                         f"{', '.join(columns)})")
    for c in columns:
        if c not in d.columns:
            d[c] = np.nan
    el = pd.to_numeric(d["element"], errors="coerce").to_numpy(float)
    bad = np.flatnonzero(~np.isfinite(el) | (el != np.round(el)))
    if len(bad):
        raise ValueError(f"{where(bad)}: element must be an integer (the 0-based row of the mesh file)")
    el = el.astype(int)
    bad = np.flatnonzero((el < 0) | (el >= n_els))
    if len(bad):
        raise ValueError(f"{where(bad)}: element {el[bad][:10].tolist()} out of range (the mesh has "
                         f"{n_els} elements, rows 0 to {n_els - 1})")
    side_str = d["side"].astype(str).str.strip().str.lower().to_numpy()
    bad = np.flatnonzero(~np.isin(side_str, _SIDES))
    if len(bad):
        raise ValueError(f"{where(bad)}: side must be 'minus' or 'plus', got "
                         f"{sorted(set(d['side'].astype(str)[bad]))}")
    side = (side_str == "plus").astype(int)
    key = el * 2 + side
    _, first, counts = np.unique(key, return_index=True, return_counts=True)
    if (counts > 1).any():
        dup = np.flatnonzero(np.isin(key, key[first[counts > 1]]))
        raise ValueError(f"{where(dup)}: element side listed more than once "
                         f"({sorted({(int(el[i]), _SIDES[side[i]]) for i in dup})[:10]})")
    return d, el, side, where


def _positive_values(d, c, rows, where, what, allow_zero=False):
    v = pd.to_numeric(d[c], errors="coerce").to_numpy(float)[rows]
    ok = np.isfinite(v) & ((v >= 0) if allow_zero else (v > 0))
    bad = rows[~ok]
    if len(bad):
        raise ValueError(f"{where(bad)}: {c} must be finite and {'non-negative' if allow_zero else 'positive'}"
                         f" ({what})")
    return v


def rheology_from_table(table, n_els):
    """Per-element rheology arrays (RHEOLOGY_KEYS) from a long-format table: one row per viscous element
    side, columns element, side, model, eta_M, mu_K, eta_K (see `Mesh`). Sides not listed are elastic."""
    d, el, side, where = _read_side_table(table, "rheology", n_els, ("model", "eta_M", "mu_K", "eta_K"))
    model = d["model"].astype(str).str.strip().str.lower().to_numpy()
    bad = np.flatnonzero(~np.isin(model, list(RHEOLOGY_MODELS)))
    if len(bad):
        raise ValueError(f"{where(bad)}: unknown model {sorted(set(d['model'].astype(str)[bad]))} "
                         f"(models: {', '.join(RHEOLOGY_MODELS)})")
    out = {k: np.full(n_els, np.inf) for k in RHEOLOGY_KEYS}
    given = {c: pd.to_numeric(d[c], errors="coerce").notna().to_numpy() for c in _RHEOLOGY_VALUES}
    for m, needs in RHEOLOGY_MODELS.items():
        rows = np.flatnonzero(model == m)
        if not len(rows):
            continue
        for c in _RHEOLOGY_VALUES:
            if c in needs:
                missing = rows[~given[c][rows]]
                if len(missing):
                    raise ValueError(f"{where(missing)}: model {m!r} needs {c} (missing or not a number)")
                v = _positive_values(d, c, rows, where, f"model {m!r}")
                for s in (0, 1):
                    r = side[rows] == s
                    out[f"{_RHEOLOGY_VALUES[c]}_{_SIDES[s]}"][el[rows][r]] = v[r]
            else:
                extra = rows[given[c][rows]]
                if len(extra):
                    raise ValueError(f"{where(extra)}: model {m!r} does not use {c} (leave it empty)")
    return out


def density_from_table(table, n_els):
    """Per-element densities (DENSITY_KEYS) from a long-format table: columns element, side, rho (see
    `Mesh`). Sides not listed are void (density 0)."""
    d, el, side, where = _read_side_table(table, "density", n_els, ("rho",))
    rows = np.arange(len(d))
    v = _positive_values(d, "rho", rows, where, "density; sides not listed are void", allow_zero=True)
    out = {k: np.zeros(n_els) for k in DENSITY_KEYS}
    for s in (0, 1):
        out[DENSITY_KEYS[s]][el[side == s]] = v[side == s]
    return out


def _is_long_table(table):
    return isinstance(table, (str, os.PathLike, pd.DataFrame)) or "element" in dict(table)


def _check_rheology(rheology, n_els):
    """Validated per-element rheology arrays (all of RHEOLOGY_KEYS, default inf), or None. `rheology` is
    a long-format table (`rheology_from_table`) or a dict of per-element arrays keyed by RHEOLOGY_KEYS."""
    if rheology is None:
        return None
    if _is_long_table(rheology):
        return rheology_from_table(rheology, n_els)
    rheology = dict(rheology)
    unknown = set(rheology) - set(RHEOLOGY_KEYS)
    if unknown:
        raise ValueError(f"rheology keys must be among {RHEOLOGY_KEYS} (per-element arrays), got "
                         f"{sorted(unknown)}; or give a long-format table with columns element, side, model, "
                         "eta_M, mu_K, eta_K")
    out = {}
    for k in RHEOLOGY_KEYS:
        v = np.broadcast_to(np.asarray(rheology.get(k, np.inf), dtype=float), (n_els,)).copy()
        if not (v > 0).all():
            raise ValueError(f"rheology {k} must be positive (inf switches the element off)")
        out[k] = v
    for s in _SIDES:
        eta, mu_k, eta_k = (np.isfinite(out[f"{p}_{s}"]) for p in ("eta", "mu_K", "eta_K"))
        bad = np.flatnonzero(mu_k != eta_k)
        if len(bad):
            raise ValueError(f"rheology: element(s) {bad[:10].tolist()} have only one of mu_K_{s} / eta_K_{s} "
                             "(a Kelvin element needs both)")
        bad = np.flatnonzero(mu_k & ~eta)
        if len(bad):
            raise ValueError(f"rheology: element(s) {bad[:10].tolist()} have a Kelvin element but no eta_{s} "
                             "(only Maxwell and Burgers bodies are offered)")
    return out


def _check_density(density, n_els):
    """Validated per-element densities (DENSITY_KEYS, default 0), or None. `density` is a long-format
    table (`density_from_table`) or a dict of per-element arrays keyed by DENSITY_KEYS."""
    if density is None:
        return None
    if _is_long_table(density):
        return density_from_table(density, n_els)
    density = dict(density)
    unknown = set(density) - set(DENSITY_KEYS)
    if unknown:
        raise ValueError(f"density keys must be among {DENSITY_KEYS} (per-element arrays), got "
                         f"{sorted(unknown)}; or give a long-format table with columns element, side, rho")
    out = {}
    for k in DENSITY_KEYS:
        v = np.broadcast_to(np.asarray(density.get(k, 0.0), dtype=float), (n_els,)).copy()
        if not (np.isfinite(v) & (v >= 0)).all():
            raise ValueError(f"density {k} must be finite and non-negative")
        out[k] = v
    return out


class Mesh:
    """A boundary mesh: elements, their source type, and the basis used for each type.

    Parameters
    ----------
    els : addict.Dict
        Standardized element geometry.
    labels : "slip" | "force" | sequence of "s"/"f", optional
        Source type of every element. If omitted, it follows bc_type: elements
        with bc_type "h" are force elements, all others slip elements.
    basis : dict, optional
        {"slip": ..., "force": ...}. Defaults: "quadratic" slip, "hat" force (one quadratic hat per force
        element, `force_hats`).
        For `solve`: slip "quadratic" (general form with continuity rows) or
        "hat" (one-ring hats); force "hat" (the default; "trapezoid" is the older basis).
    connectivity : dict, optional
        {"slip": (n, 3) int, "force": (m, 3) int} with *global* element
        indices. Optional for "hat" and "trapezoid"; defaults from the mesh
        topology: one-ring hats on every non-tip slip element. Force hats (the
        default force basis) need no connectivity: one hat per force element, free
        at every chain end and cut at fault crossings (`force_hats`). For the
        optional trapezoids the default layout centres a trapezoid on every other
        element along each force chain; where a chain ends on a slip element
        (`mesh.force_open_ends`) it adds an open-end patch [e, e, e] (a free force
        value at the tip, see `trapezoid_coefficients`) and counts the stride from
        that end.
        Slip hats next to a triple junction (three slip elements sharing a node, e.g. a
        fault breaking the free surface) need all neighbours of their centre: give such
        rows a 4th element (columns 4 and up, -1 where unused), e.g. [e1, e2, e3, e4]
        with e2 the centre and e4 the third branch at the junction (`one_ring_support`).
        Each value may also be the path of a CSV file, or a pandas DataFrame, with one
        patch per row: element columns e1, e2, e3[, e4] (0-based rows of the mesh file),
        and optionally boundary-condition columns BC_type_1, value_1, BC_type_2, value_2
        (or BC_type, value), which apply at the centre element e2: the condition of each
        patch is then given with the patch rather than per element (bc_type / bc_value
        may be left out; given ones must agree). A file without a header holds element
        indices only. `connectivity_table` writes such a table from a mesh.
        The connectivity is the user's choice; `solve` warns about layouts that
        cause known problems (a trapezoid spanning a node where a fault crosses
        the chain, `TrapezoidCrossingWarning`) and `split_force_trapezoids`
        suggests a fix.
    bc_type : sequence of str (same type on all components), or (n_els, 2) with one
        type per component in plane strain (column 0/1 of bc_type: x/y for global
        types, shear/normal for local types; CSV BC_type_1 / BC_type_2). Boundary
        condition of each element, used by `solve`:
        "s": slip (local shear, normal) at the element centre (slip elements);
        "u" (alias "u_global"): displacement (global x, y; antiplane z);
        "u_local": displacement (local shear, normal; antiplane z, same as "u");
        "t" (alias "t_global"): traction (global x, y; antiplane sigma.n);
        "t_local": traction (local shear, normal);
        "h": material interface (force elements): a jump in mu_minus / mu_plus, or, with equal
        moduli, in the viscous parameters or the density (companion files).
        Local and global types may be mixed across the two columns, e.g.
        ["t_local", "u_local"] with values (0, 0) is a roller: no shear traction
        (column 0, along the element), no normal displacement (column 1). "u" /
        "u_local" on slip elements are sampled on the -n side (`solve(side=)`), which
        must be the inside of the body on a boundary.
    bc_value : (n_els,) or (n_els, 2) array
        Prescribed values (ignored for "h").
    mu_minus, mu_plus : (n_els,) arrays
        Shear modulus on the -n and +n side of each element (n = element unit
        normal). Required by `solve`. Interface ("h") elements: the two materials.
        Traction ("t") elements, e.g. a free surface: the modulus of the material
        that boundary belongs to (true traction = mu_side / mu S.n); give it on
        both sides, and make it match the adjacent interface side. The reference
        mu of the kernels is arbitrary (1 is fine). Check with `plot_mesh`: every
        closed polygon of "t" and "h" elements should enclose one uniform modulus.
    rheology : path, DataFrame or dict, optional
        Linear viscoelastic parameters per element side, used by `ViscoelasticOperator`
        (not by `solve`). A long-format table (CSV path, DataFrame, or dict of columns), one
        row per viscous element side:

            element,side,model,eta_M,mu_K,eta_K
            12,minus,maxwell,1e19,,
            12,plus,burgers,1e19,3e10,1e17

        `element` is the 0-based row of the mesh file (as in the connectivity files), `side`
        is "minus" or "plus" (the -n / +n side of the element as stored), `model` is
        "maxwell" (eta_M) or "burgers" (eta_M, and the Kelvin element mu_K, eta_K). A
        required value missing, a value the model does not use, an element side listed
        twice, an element out of range, or an unknown model or side is an error. Sides not
        listed are elastic. Slip elements need the parameters of the material on each side
        too (a fault in a viscous region has the same eta on both sides).
        Stored as `mesh.rheology`, per-element arrays on each side (RHEOLOGY_KEYS: eta_minus,
        eta_plus from eta_M; mu_K_minus, ...; eta_K_minus, ...), infinite where off.
        `rheology_table` writes the table back. (A dict keyed by RHEOLOGY_KEYS, scalars or
        (n_els,) arrays with inf for off, is also accepted.)
    slip_gradient_frame : "auto" (default), "local" or "global", optional
        Frame of the slip-gradient continuity at nodes shared by two slip elements (slip hats and the
        general quadratic form). "local" makes each element's own (shear, normal) slip gradient continuous,
        so every rigid motion of the polygon is represented exactly (second-order shear traction on curved
        faults); "global" is the (x, y) form used before 2026-12, first order in shear on curved faults;
        "auto" is local at every node of prescribed-slip faults (bc_type "s"): smooth nodes, corners and
        junctions, where it admits every rigid block motion; and global on solved-slip boundaries (free surfaces,
        cracks, "u" walls), where the element-mean traction rows are already second order
        (`Mesh.slip_gradient_global_points`; notes/curved_faults_theory.md). All three are identical on straight
        runs.
    density : path, DataFrame or dict, optional
        Density per element side, the same long format with columns element, side, rho.
        Sides not listed are void (density 0). Stored as `mesh.density` (DENSITY_KEYS:
        rho_minus, rho_plus); `density_table` writes it back. Used by `solve(gravity=...)` and
        the plane-strain viscoelastic operator with gravity (notes/viscoelastic_theory.md section 4). (A dict keyed
        by DENSITY_KEYS is also accepted.)
    """

    def __init__(self, els, labels=None, basis=None, connectivity=None, bc_type=None,
                 bc_value=None, mu_minus=None, mu_plus=None, rheology=None, density=None,
                 slip_gradient_frame=None):
        n_els = len(els.x_centers)
        if bc_type is not None:
            bc_type = np.asarray(bc_type).astype(str)
            if bc_type.ndim == 1:
                bc_type = np.stack((bc_type, bc_type), axis=1)
            if bc_type.shape != (n_els, 2):
                raise ValueError(f"bc_type must have shape ({n_els},) or ({n_els}, 2), got {bc_type.shape}")
            bc_type = _canonical_bc_types(bc_type, "Mesh")
        # connectivity first: its rows may carry boundary conditions (and so the labels)
        connectivity = dict(connectivity or {})
        unknown = set(connectivity) - set(_KINDS)
        if unknown:
            raise ValueError(f"connectivity keys must be 'slip'/'force', got {sorted(unknown)}")
        conn_bc = {}
        for k, v in list(connectivity.items()):
            c, bc = _connectivity_input(v, k)
            connectivity[k] = None if c is None else _check_connectivity(c, n_els, k)
            if bc is not None:
                conn_bc[k] = bc
        if bc_value is not None:
            bc_value = np.asarray(bc_value, dtype=float)
            if bc_value.ndim == 1:
                bc_value = np.stack((bc_value, np.zeros(n_els)), axis=1)
        if conn_bc:
            bc_type, bc_value, labels = _merge_connectivity_bcs(
                connectivity, conn_bc, n_els, bc_type, bc_value, labels)
        if labels is None:
            if bc_type is None:
                raise TypeError("Mesh needs labels or bc_type")
            labels = np.where((bc_type == "h").any(axis=1), "f", "s")
        if isinstance(labels, str):
            if labels not in _KINDS:
                raise ValueError(f"labels must be 'slip', 'force' or per-element 's'/'f', got {labels!r}")
            labels = np.full(n_els, labels[0])
        labels = np.asarray(labels).astype(str)
        if labels.shape != (n_els,):
            raise ValueError(f"labels must have shape ({n_els},), got {labels.shape}")
        bad = sorted(set(labels.tolist()) - {"s", "f"})
        if bad:
            raise ValueError(f"labels must be 's' or 'f', got {bad}")

        basis = dict(basis or {})
        unknown = set(basis) - set(_KINDS)
        if unknown:
            raise ValueError(f"basis keys must be 'slip'/'force', got {sorted(unknown)}")

        self.els = els
        self.labels = labels
        self.kinds = [k for k in _KINDS if (labels == k[0]).any()]
        self.basis = {}
        self.connectivity = {}
        for k in self.kinds:
            b = basis.get(k, _DEFAULT_BASIS[k])
            if b not in _BASES[k]:
                raise ValueError(f"basis {b!r} is not available for {k}; choose from {_BASES[k]}")
            c = connectivity.get(k)
            if b in _PATCH_BASES and c is not None:  # None: one-ring patches
                if not (labels[c[c >= 0]] == k[0]).all():
                    raise ValueError(f"{k} connectivity refers to elements not labelled {k[0]!r}")
                centres, counts = np.unique(c[:, 1], return_counts=True)
                if (counts > 1).any():
                    raise ValueError(f"{k} connectivity: element(s) {centres[counts > 1].tolist()} are the "
                                     "centre (e2) of more than one row (each element is the centre of at most "
                                     "one patch; repeated patches make the system singular)")
            elif c is not None:
                raise ValueError(f"connectivity[{k!r}] is only used with patch bases, not {b!r}")
            if k == "force" and b == "hat" and c is not None:
                raise ValueError("force hats follow the mesh topology (one hat per force element): give no force "
                                 "connectivity")
            self.basis[k], self.connectivity[k] = b, c
        for k in set(basis) | set(connectivity):
            if k not in self.kinds:
                raise ValueError(f"basis/connectivity given for {k!r} but no element is labelled {k[0]!r}")
        if self.basis.get("slip") == "hat" and self.connectivity.get("slip") is not None:
            idx = np.flatnonzero(labels == "s")
            g2l = np.full(n_els, -1)
            g2l[idx] = np.arange(len(idx))
            c = self.connectivity["slip"]
            issues = hat_connectivity_issues(_subset_els(els, idx), np.where(c >= 0, g2l[c], -1), index=idx)
            if issues:
                warnings.warn(
                    "slip hat connectivity: " + "; ".join(issues[:6])
                    + (f"; ... ({len(issues)} issues)" if len(issues) > 6 else "")
                    + ". mesh.connectivity_table('slip', ...) writes the default (one-ring) rows to start from.",
                    HatConnectivityWarning,
                    stacklevel=2,
                )
        # nodes where a fault crosses a force chain: `solve` warns if a trapezoid spans one
        self.fault_crossings = fault_crossings(els, labels)
        # force-chain ends on a slip element (e.g. an interface meeting the free surface): open,
        # not tapered; the default trapezoid stride counts from them
        self.force_open_ends = force_open_ends(els, labels, bc_type)
        # junctions of three or more force elements (interfaces meeting): every branch ends open
        self.force_junctions = force_junctions(els, labels)
        if (self.basis.get("force") == "trapezoid" and self.connectivity.get("force") is None
                and len(self.force_open_ends) + len(self.force_junctions)):
            idx = np.flatnonzero(labels == "f")
            self.connectivity["force"] = idx[trapezoid_connectivity(
                _subset_els(els, idx), breaks=np.r_[self.force_open_ends, self.force_junctions])]
        bad = overlap_refinement_issues(els, labels)
        if len(bad):
            shown = ", ".join(f"({p[0]:.6g}, {p[1]:.6g})" for p in bad[:5])
            more = f", ... ({len(bad)} nodes)" if len(bad) > 5 else ""
            warnings.warn(
                f"slip and force elements overlap, but slip node(s) {shown}{more} are not force nodes: a slip "
                "element does not hold an integer number of force elements. Recommended: M >= 1 force "
                "elements per slip element (every slip node in the overlap also a force node), to avoid "
                "oscillatory or singular behaviour.",
                OverlapRefinementWarning,
                stacklevel=2,
            )
        gaps = node_gaps(els)
        if len(gaps):
            shown = ", ".join(f"({p[0, 0]:.6g}, {p[0, 1]:.6g}) / ({p[1, 0]:.6g}, {p[1, 1]:.6g}) "
                              f"[{np.hypot(*(p[0] - p[1])):.1e} apart]" for p in gaps[:5])
            more = f", ... ({len(gaps)} pairs)" if len(gaps) > 5 else ""
            warnings.warn(
                f"element end points nearly coincide but are not identical: {shown}{more}. They are "
                "treated as separate open tips (slip and force taper to zero there; a closed loop "
                "becomes an open chain). If they should be one node, make the coordinates identical "
                "in the mesh file.",
                MeshGapWarning,
                stacklevel=2,
            )
        if bc_type is not None:
            for e in range(n_els):
                kind = "slip" if labels[e] == "s" else "force"
                allowed = _BC_FOR[kind]
                if not set(bc_type[e]) <= set(allowed):
                    raise ValueError(f"element {e} ({kind}): bc_type {bc_type[e].tolist()} not in {allowed}")
                if "h" in bc_type[e] and not (bc_type[e] == "h").all():
                    raise ValueError(f"element {e}: 'h' applies to both components")
        if bc_value is not None:
            bc_value = np.asarray(bc_value, dtype=float)
            if bc_value.ndim == 1:
                bc_value = np.stack((bc_value, np.zeros(n_els)), axis=1)
            if bc_value.shape != (n_els, 2):
                raise ValueError(f"bc_value must have shape ({n_els},) or ({n_els}, 2), got {bc_value.shape}")
        mus = []
        for name, m in (("mu_minus", mu_minus), ("mu_plus", mu_plus)):
            if m is not None:
                m = np.broadcast_to(np.asarray(m, dtype=float), (n_els,)).copy()
                if not (m > 0).all():
                    raise ValueError(f"{name} must be positive")
            mus.append(m)
        self.bc_type, self.bc_value = bc_type, bc_value
        self.mu_minus, self.mu_plus = mus
        self.rheology = _check_rheology(rheology, n_els)
        self.density = _check_density(density, n_els)
        self.slip_gradient_frame = _check_gradient_frame(slip_gradient_frame)
        self._cache = {}  # per-type subsets and basis transforms (build a new Mesh after editing els)

    @classmethod
    def from_csv(cls, path, *, basis=None, connectivity=None, rheology=None, density=None, reorder=False,
                 length_scale=1.0, slip_gradient_frame=None):
        """Mesh from a CSV file, one row per element.

        Columns: x1, z1, x2, z2, mu_minus, mu_plus, and the boundary conditions as

        - plane strain, one type and value per component:
          BC_type_1, value_1, BC_type_2, value_2, read into column 0/1 of bc_type /
          bc_value: x/y for global types ("u", "t"), shear/normal for local types
          ("s", "u_local", "t_local"); "h" must be on both components;
        - antiplane (one component): BC_type, value;
        - shorthand, the same type on both components: BC_type, value[, value2].

        The boundary-condition columns may be left out when the connectivity files carry
        them instead (BC columns on each patch row, applied at its centre element; see
        `Mesh` and `connectivity_table`); then every element must be in a row of one of
        the connectivity files, which also gives its source type. An optional `label`
        column ("s" slip, "f" force) gives the source type explicitly, e.g. for a force
        element that is in no trapezoid (it then carries no force).

        Viscoelastic properties and densities are not mesh columns: they go in the companion
        files `rheology` (element, side, model, eta_M, mu_K, eta_K) and `density` (element,
        side, rho), keyed to the rows of this file (see `Mesh`).

        reorder=True swaps the end points of every element with x2 < x1, which reverses its
        normal. The element keeps its row, and its sides are swapped with it so every material
        stays where it was: mu_minus / mu_plus, the viscous parameters (minus / plus rows of
        the rheology file) and the densities used by gravity (density file). Set
        reorder=False (the default) for no automatic flipping. Boundary values and connectivity are not changed. `from_csv` warns
        (`ReorderedElementsWarning`) and lists the elements.

        Coordinates are divided by length_scale (e.g. 1e3 for metres -> km).
        """
        # round_trip: the default parser can be 1 ulp off, so a mesh written with to_csv would not
        # read back bit for bit (and the operators built from it would differ at round-off)
        d = pd.read_csv(path, float_precision="round_trip")
        missing = {"x1", "z1", "x2", "z2", "mu_minus", "mu_plus"} - set(d.columns)
        per_component = {"BC_type_1", "BC_type_2", "value_1", "value_2"}
        has_bc = bool((per_component | {"BC_type", "value"}) & set(d.columns))
        if per_component & set(d.columns):
            missing |= per_component - set(d.columns)
            if "BC_type" in d.columns:
                raise ValueError(f"{path}: give either BC_type or BC_type_1 / BC_type_2, not both")
        elif has_bc:
            missing |= {"BC_type", "value"} - set(d.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        old = [c for c in d.columns if c in RHEOLOGY_KEYS or c in DENSITY_KEYS or c == "rho"]
        if old:
            raise ValueError(
                f"{path}: column(s) {old} are not read from the mesh file. Viscoelastic properties and "
                "densities go in companion files keyed to the mesh rows: Mesh.from_csv(mesh, "
                "rheology='rheology.csv', density='density.csv'), with columns element, side, model, eta_M, "
                "mu_K, eta_K and element, side, rho (mesh.rheology_table() / density_table() write them)")
        els = _core.initialize_els()
        els.x1, els.y1 = d["x1"].to_numpy(float) / length_scale, d["z1"].to_numpy(float) / length_scale
        els.x2, els.y2 = d["x2"].to_numpy(float) / length_scale, d["z2"].to_numpy(float) / length_scale
        flipped = np.flatnonzero(els.x2 < els.x1) if reorder else np.zeros(0, dtype=int)
        _core.standardize_els_geometry(els, reorder=reorder)
        n = len(els.x1)
        mu_minus, mu_plus = np.array(d["mu_minus"], dtype=float), np.array(d["mu_plus"], dtype=float)
        if len(flipped):
            # the normal of a reversed element points the other way: swap its sides so the materials stay put
            mu_minus[flipped], mu_plus[flipped] = mu_plus[flipped], mu_minus[flipped].copy()
            rheology, density = _check_rheology(rheology, n), _check_density(density, n)
            pairs = [(rheology, f"{p}_minus", f"{p}_plus") for p in ("eta", "mu_K", "eta_K")]
            pairs.append((density, *DENSITY_KEYS))
            for tab, km, kp in pairs:
                if tab is not None:
                    tab[km][flipped], tab[kp][flipped] = tab[kp][flipped], tab[km][flipped].copy()
            shown = flipped[:10].tolist()
            more = f", ... ({len(flipped)} elements)" if len(flipped) > 10 else ""
            # chain nodes (two elements of one source type) where the elements now meet head to head or tail
            # to tail (a closed loop, or a chain turning back in x, is only partly flipped): bemcs cannot
            # handle mixed orientations along a chain
            lab = d["label"].astype(str).str.strip().to_numpy() if "label" in d.columns else np.full(n, "")
            nodes = {}
            for e in range(n):
                for k, (px, py) in enumerate(((els.x1[e], els.y1[e]), (els.x2[e], els.y2[e]))):
                    nodes.setdefault((px, py, lab[e]), []).append((e, k))
            is_flipped = np.zeros(n, bool)
            is_flipped[flipped] = True
            mixed = sorted((min(a, b), max(a, b)) for v in nodes.values() if len(v) == 2
                           for (a, ka), (b, kb) in [v] if ka == kb and (is_flipped[a] or is_flipped[b]))
            mixed_msg = ""
            if mixed:
                mixed_msg = (
                    f" Element pair(s) {[tuple(map(int, m)) for m in mixed[:5]]}"
                    f"{' ...' if len(mixed) > 5 else ''} now meet head to head or tail to tail (a closed loop or "
                    "a chain turning back in x is only partly flipped); bemcs needs a consistent orientation "
                    "along each chain, so this mesh will fail: use reorder=False.")
            warnings.warn(
                f"{path}: reorder=True swapped the end points of element(s) {shown}{more} (x2 < x1), which "
                "reverses their normals. Their minus / plus sides were swapped with them, so every material stays "
                "where it was: the shear moduli (mu_minus / mu_plus), the viscous parameters (eta_M, mu_K, eta_K of "
                "the rheology file) and the densities used by gravity (rho of the density file). Boundary values "
                "and connectivity were not changed, and they follow the reversed element. What can go wrong: "
                "antiplane 's', 't' and 't_local' values and plane-strain 't' (global) values now act in the "
                "opposite sense (slip and loads reversed) unless you negate them (plane-strain 's' and 't_local' "
                "values are unaffected); 'u' / 'u_local' are sampled on the -n side, which is now the other side "
                "of the boundary (outside the body), and no change of value fixes that. If you do not "
                "want automatic element flipping, set reorder=False (the default) to keep the file's orientation."
                + mixed_msg,
                ReorderedElementsWarning,
                stacklevel=2,
            )
        if not has_bc:
            bc_type = value = None
        elif "BC_type_1" in d.columns:
            bc_type = np.stack((d["BC_type_1"].to_numpy(str), d["BC_type_2"].to_numpy(str)), axis=1)
            value = np.stack((d["value_1"].to_numpy(float), d["value_2"].to_numpy(float)), axis=1)
        else:
            bc_type = d["BC_type"].to_numpy(str)
            value = d["value"].to_numpy(float)
            if "value2" in d.columns:
                value = np.stack((value, d["value2"].to_numpy(float)), axis=1)
        labels = d["label"].astype(str).str.strip().to_numpy() if "label" in d.columns else None
        return cls(
            els, labels=labels, basis=basis, connectivity=connectivity, bc_type=bc_type,
            slip_gradient_frame=slip_gradient_frame,
            bc_value=value, mu_minus=mu_minus, mu_plus=mu_plus, rheology=rheology, density=density,
        )

    @property
    def n_els(self):
        return len(self.labels)

    def elements(self, kind):
        """Global indices of the elements of one source type."""
        return np.flatnonzero(self.labels == kind[0])

    def subset(self, kind):
        """(els, global indices, connectivity in subset indices) for one source type.
        Cached: build a new Mesh after changing its elements."""
        key = ("subset", kind)
        if key not in self._cache:
            self._cache[key] = self._subset(kind)
        return self._cache[key]

    def trapezoid_restart_points(self, tol=1e-9):
        """Points where the force trapezoid stride should restart: fault crossings, ends
        of slip/force overlaps whose slip elements are not all prescribed-slip ("s")
        elements, open force ends, and force junctions (`force_junctions`). A prescribed-slip fault tapers smoothly (zero
        slip and slope) where it ends, so the end of its overlap with an interface needs
        no restart; a traction ("t") crack has singular stress at its tip, which does.
        (A fault crossing an interface keeps a slip gradient there, so crossings always
        count.)"""
        pts = []
        coincident = set(coincident_force_elements(self.els, self.labels, tol).tolist())
        s_idx = self.elements("slip") if "slip" in self.kinds else np.zeros(0, dtype=int)
        f_idx = self.elements("force") if "force" in self.kinds else np.zeros(0, dtype=int)
        for px, py in self.fault_crossings:
            adj = [e for e in f_idx if (np.isclose(self.els.x1[e], px) and np.isclose(self.els.y1[e], py))
                   or (np.isclose(self.els.x2[e], px) and np.isclose(self.els.y2[e], py))]
            overlap_end = any(e in coincident for e in adj)
            if overlap_end and self.bc_type is not None:
                touching = [e for e in s_idx if _on_slip(np.array([[px, py]]), self.els, np.array([e]), tol)[0]]
                if touching and all((self.bc_type[e] == "s").all() for e in touching):
                    continue
            pts.append((px, py))
        return np.r_[np.array(pts, dtype=float).reshape(-1, 2), self.force_open_ends, self.force_junctions]

    def patch_connectivity(self, kind):
        """The patches in use for one source type with a patch basis, as connectivity rows
        (global element indices, -1 padded): the given connectivity, or the default layout
        (one-ring hats, `one_ring_connectivity`; trapezoids, `trapezoid_connectivity` with
        the open-end patches)."""
        b = self.basis[kind]
        if b not in _PATCH_BASES:
            raise ValueError(f"{kind} uses the {b!r} basis, which has no patches")
        if self.connectivity[kind] is not None:
            return self.connectivity[kind].copy()
        if kind == "force" and b == "hat":
            raise ValueError("force hats have no connectivity rows: one hat per force element (`force_hats`)")
        sub, idx, _ = self.subset(kind)
        local = one_ring_connectivity(sub) if b == "hat" else trapezoid_connectivity(sub)
        return np.where(local >= 0, idx[local], -1)

    def connectivity_table(self, kind, *, geometry, bc=True):
        """The patches of one source type as a connectivity table (pandas DataFrame), ready
        for `to_csv(path, index=False)`: element columns e1, e2 (centre), e3[, e4 ...] (-1
        where unused; e4 holds the third branch of a triple junction), and with bc=True the
        boundary condition of each centre element from this mesh: BC_type, value
        (antiplane) or BC_type_1, value_1, BC_type_2, value_2 (plane strain). A mesh file
        with only geometry and moduli, plus these files, describes the whole problem."""
        if geometry not in _GEOMETRIES:
            raise ValueError(f"geometry must be one of {_GEOMETRIES}, got {geometry!r}")
        conn = self.patch_connectivity(kind)
        t = pd.DataFrame({f"e{j + 1}": conn[:, j] for j in range(conn.shape[1])})
        if bc:
            if self.bc_type is None:
                raise ValueError("this mesh has no boundary conditions (bc=False writes the elements only)")
            c = conn[:, 1]
            value = np.zeros((self.n_els, 2)) if self.bc_value is None else self.bc_value
            if geometry == "antiplane":
                t["BC_type"], t["value"] = self.bc_type[c, 0], value[c, 0]
            else:
                for j in range(2):
                    t[f"BC_type_{j + 1}"], t[f"value_{j + 1}"] = self.bc_type[c, j], value[c, j]
        return t

    def domain(self, *, geometry, side=-1):
        """Regions, bodies and rigid-body null modes (`bemcs.domain.analyze`); `print` it for a summary.
        Cached per (geometry, side): build a new Mesh after editing it."""
        key = ("domain", geometry, side)
        if key not in self._cache:
            from .domain import analyze, property_issues
            self._cache[key] = analyze(self, geometry=geometry, side=side)
            if not any(k[0] == "domain" for k in self._cache if k != key):  # once per mesh
                for msg in property_issues(self, self._cache[key]):
                    warnings.warn(msg, MeshPropertyWarning, stacklevel=2)
        return self._cache[key]

    def rheology_table(self):
        """The rheology as a long-format table (pandas DataFrame), ready for `to_csv(path,
        index=False)` and `from_csv(..., rheology=path)`: one row per viscous element side,
        columns element, side, model, eta_M, mu_K, eta_K (empty where the model does not use
        them)."""
        rows = []
        if self.rheology is not None:
            rh = self.rheology
            for e in range(self.n_els):
                for s in _SIDES:
                    if np.isfinite(rh[f"eta_{s}"][e]):
                        burgers = np.isfinite(rh[f"mu_K_{s}"][e])
                        rows.append((e, s, "burgers" if burgers else "maxwell", rh[f"eta_{s}"][e],
                                     rh[f"mu_K_{s}"][e] if burgers else np.nan,
                                     rh[f"eta_K_{s}"][e] if burgers else np.nan))
        return pd.DataFrame(rows, columns=["element", "side", "model", "eta_M", "mu_K", "eta_K"])

    def density_table(self):
        """The densities as a long-format table (pandas DataFrame), columns element, side, rho:
        one row per element side with non-zero density (sides not listed are void)."""
        rows = []
        if self.density is not None:
            for e in range(self.n_els):
                for s, k in zip(_SIDES, DENSITY_KEYS):
                    if self.density[k][e] != 0:
                        rows.append((e, s, self.density[k][e]))
        return pd.DataFrame(rows, columns=["element", "side", "rho"])

    def split_force_trapezoids(self, points=None, tol=1e-9):
        """Force trapezoids (global element indices) with the stride restarted at
        `points` (default: `self.trapezoid_restart_points()`), a suggestion for the connectivity
        file when `solve` raises `TrapezoidCrossingWarning`. Save it with e.g.
        np.savetxt("connectivity.csv", conn, fmt="%d", delimiter=",")."""
        idx = self.elements("force")
        sub = _subset_els(self.els, idx)
        pts = self.trapezoid_restart_points(tol) if points is None else points
        return idx[trapezoid_connectivity(sub, breaks=pts, tol=tol)]

    def transform(self, kind, *, geometry):
        """Basis transform of one source type (`basis_transform`; the identity for the
        element basis). Cached."""
        key = ("transform", kind, geometry)
        if key not in self._cache:
            sub, _, conn = self.subset(kind)
            breaks = (self.trapezoid_restart_points()
                      if kind == "force" and self.basis[kind] in ("trapezoid", "hat") else None)
            self._cache[key] = basis_transform(sub, kind=kind, basis=self.basis[kind], geometry=geometry,
                                               connectivity=conn, breaks=breaks,
                                               gradient_frame=self._slip_gradient_frame(),
                                               global_points=self.slip_gradient_global_points()
                                               if kind == "slip" else None)
        return self._cache[key]

    def _slip_gradient_frame(self):
        """The mesh's slip_gradient_frame; a Mesh pickled before the option existed (2026-12) has none and gets
        the default."""
        return getattr(self, "slip_gradient_frame", None) or DEFAULT_SLIP_GRADIENT_FRAME

    def slip_gradient_global_points(self):
        """Two-element slip nodes that keep the global-frame gradient rows under slip_gradient_frame="auto"
        (`slip_gradient_global_points`: corners, and nodes not shared by two prescribed-slip elements, bc_type
        "s" on both components; without bc_type every slip element counts as prescribed). Cached."""
        key = ("slip_gradient_global_points",)
        if key not in self._cache:
            sub, idx, _ = self.subset("slip")
            prescribed = None if self.bc_type is None else (self.bc_type[idx] == "s").all(axis=1)
            self._cache[key] = slip_gradient_global_points(sub, prescribed)
        return self._cache[key]

    def _transform_sparse(self, kind, *, geometry):
        """Sparse copy of `transform` (None for the element basis or a transform that is not sparse). Cached."""
        key = ("transform_sparse", kind, geometry)
        if key not in self._cache:
            self._cache[key] = (None if _is_element_basis(kind, self.basis[kind])
                                else _sparse_transform(self.transform(kind, geometry=geometry), geometry))
        return self._cache[key]

    def _subset(self, kind):
        idx = self.elements(kind)
        sub = self.els if len(idx) == self.n_els else _subset_els(self.els, idx)
        conn = self.connectivity[kind]
        if conn is not None:
            g2l = np.full(self.n_els, -1)
            g2l[idx] = np.arange(len(idx))
            conn = np.where(conn >= 0, g2l[conn], -1)
        return sub, idx, conn

    def __repr__(self):
        parts = [f"{k}: {len(self.elements(k))} elements, {self.basis[k]} basis" for k in self.kinds]
        return f"Mesh({self.n_els} elements; " + "; ".join(parts) + ")"

    # --- layout of the flattened coefficient vector x = [slip; force] -------------

    def n_src(self, kind):
        """Number of source coefficients of one type (axis 1 of the kernels)."""
        b = self.basis[kind]
        n = len(self.elements(kind))
        if b in _PATCH_BASES and self.connectivity[kind] is None:  # default patches
            key = ("n_src", kind)
            if key not in self._cache:
                sub, _, _ = self.subset(kind)
                self._cache[key] = len(patch_elements(sub, b, kind=kind))
            return self._cache[key]
        if b in _PATCH_BASES:
            return len(self.connectivity[kind])
        return n if b == "constant" else n * _element_nodes(kind, b)

    def columns(self, kind, *, geometry):
        """Slice of one source type in the flattened coefficient vector."""
        pe = 1 if geometry == "antiplane" else 2
        start = 0
        for k in self.kinds:
            n = pe * self.n_src(k)
            if k == kind:
                return slice(start, start + n)
            start += n
        raise ValueError(f"no element is labelled {kind[0]!r}")

    def n_columns(self, *, geometry):
        pe = 1 if geometry == "antiplane" else 2
        return pe * sum(self.n_src(k) for k in self.kinds)

    def layout(self, *, geometry):
        """`CoefficientLayout` of the solution vector / kernel source axis."""
        if geometry not in _GEOMETRIES:
            raise ValueError(f"geometry must be one of {_GEOMETRIES}, got {geometry!r}")
        pe = 1 if geometry == "antiplane" else 2
        dirs = ("z",) if pe == 1 else ("t", "n")
        kind, element, node, columns = [], [], [], {}
        for k in self.kinds:
            sub, idx, conn = self.subset(k)
            b = self.basis[k]
            if _is_element_basis(k, b):
                nn = _element_nodes(k, b)
                el, nd = np.repeat(idx, nn), np.tile(np.arange(nn), len(idx))
            elif b == "constant":
                el, nd = idx, np.full(len(idx), -1)
            else:
                el = idx[patch_elements(sub, b, conn, kind=k)]
                nd = np.full(len(el), -1)
            columns[k] = self.columns(k, geometry=geometry)
            kind += [k] * (len(el) * pe)
            element.append(np.repeat(el, pe))
            node.append(np.repeat(nd, pe))
        n = len(kind)
        return CoefficientLayout(
            geometry=geometry, basis=dict(self.basis), columns=columns, kind=np.array(kind),
            element=np.concatenate(element), node=np.concatenate(node),
            direction=np.array(dirs * (n // pe)),
        )

    def split(self, x, *, geometry):
        """{"slip": (n_src, n_dir), "force": ...} blocks of a solution vector x."""
        return self.layout(geometry=geometry).split(x)

    def node_values(self, x, kind, *, geometry, frame="local"):
        """Slip at s = -w, 0, +w of every element of that type, shape (n, 3, n_dir), or
        force at (x1, midpoint, x2), shape (n, 3, n_dir), for the quadratic force bases (hat, quadratic), or at the
        start and end node, shape (n, 2, n_dir), for the linear ones (linear, constant, trapezoid), from a
        solution x. frame: "local" (t, n) or "global" (x, y); antiplane has n_dir = 1."""
        sub, _, _ = self.subset(kind)
        c = self.element_coefficients(x, kind, geometry=geometry)
        nn = _element_nodes(kind, self.basis[kind])
        if kind == "slip":
            M, _ = slip_node_matrices(sub, geometry=geometry, reference=frame)
        elif nn == 3:
            from .force_hats import force_node_matrix_quadratic
            M = force_node_matrix_quadratic(sub, geometry=geometry, reference=frame)
        else:
            M = force_node_matrix(sub, geometry=geometry, reference=frame)
        pe = 1 if geometry == "antiplane" else 2
        return (M @ c).reshape(len(sub.x_centers), nn, pe)

    # --- continuity (general, element-DOF formulation) ------------------------------

    def tip_elements(self, kind="slip"):
        """Global indices of the tip (taper) elements of one source type: elements
        with an open end node. They get no boundary-condition row (notes/tasks.md 7.4)."""
        sub, idx, _ = self.subset(kind)
        return idx[tip_elements(sub)]

    def bc_elements(self, kind="slip"):
        """Global indices of the elements of one source type that carry a
        boundary-condition row: all except the tip elements."""
        return np.setdiff1d(self.elements(kind), self.tip_elements(kind))

    def close_collocation_points(self, tol=0.1):
        """Collocation points of `solve` that lie within tol element lengths of another
        (non-neighbouring) element; see `close_collocation_points`. Only rows that
        sample the kernels are checked (not slip "s" rows). Returns a dict of arrays
        "element", "other", "distance" (in lengths of "element")."""
        return _close_collocation_records(self, _collocation_points(self), tol)

    def continuity_operator(self, *, geometry):
        """Continuity rows A (A x = 0, or = prescribed values at open nodes) for the mesh.

        Rows are produced for quadratic slip (the general element-DOF form). Patch
        bases (hat, trapezoid) satisfy continuity by construction and the constant
        bases have none, so they get no rows. Force sources use the trapezoid basis
        (decided 2026-11-16): a mesh with "linear" force raises ValueError here.
        Each type is labelled on its own elements: slip continuity (including triple
        junctions, e.g. a fault meeting the free surface) ignores force elements, and a
        slip node is open only if it is a tip of the slip elements. A force chain that
        ends on a slip element has an open, non-tapering end (`Mesh.force_open_ends`). Returns (A, info), A of shape (n_rows, n_columns); info
        holds per-row arrays: kind, node_type ("open"/"overlap"/"triple"),
        quantity ("slip"/"gradient"/"force"), element, x, y.
        """
        if geometry not in _GEOMETRIES:
            raise ValueError(f"geometry must be one of {_GEOMETRIES}, got {geometry!r}")
        blocks, info = [], {k: [] for k in ("kind", "node_type", "quantity", "element", "x", "y")}
        n_cols = self.n_columns(geometry=geometry)
        if "force" in self.kinds and self.basis["force"] in ("linear", "quadratic"):
            raise ValueError(
                "force sources use the trapezoid basis; the general element-DOF form "
                "(basis 'linear' with continuity rows) is not supported for force"
            )
        for k in self.kinds:
            if self.basis[k] != _ELEMENT_BASIS[k]:
                continue
            sub, idx, _ = self.subset(k)
            A_k, inf = continuity_rows(sub, kind=k, geometry=geometry, gradient_frame=self._slip_gradient_frame(),
                                       global_points=self.slip_gradient_global_points() if k == "slip" else None)
            A = np.zeros((len(A_k), n_cols))
            A[:, self.columns(k, geometry=geometry)] = A_k
            blocks.append(A)
            info["kind"].append(np.full(len(A_k), k[0]))
            info["node_type"].append(inf["node_type"])
            info["quantity"].append(inf["quantity"])
            info["element"].append(idx[inf["node"] // 3])
            info["x"].append(inf["x"])
            info["y"].append(inf["y"])
        if not blocks:
            return np.zeros((0, n_cols)), {k: np.zeros(0) for k in info}
        return np.vstack(blocks), {k: np.concatenate(v) for k, v in info.items()}

    # --- from solution coefficients to element-basis coefficients and values -----

    def element_coefficients(self, x, kind, *, geometry):
        """Element-basis (quadratic slip / linear force) coefficients of one source type,
        flattened in the kernel convention, from the mesh solution vector x."""
        x = np.asarray(x, dtype=float).ravel()
        x, _ = _split_reactions(self, x, geometry)
        a = x[self.columns(kind, geometry=geometry)]
        if _is_element_basis(kind, self.basis[kind]):
            return a
        T = self.transform(kind, geometry=geometry)
        if geometry == "antiplane":
            return T @ a
        return np.einsum("slbm,bm->sl", T, a.reshape(-1, 2)).ravel()

    def values_on_elements(self, x, kind, *, geometry, n_eval=10, frame="global"):
        """Slip or force along the elements of one source type (see `values_on_elements`)."""
        sub, _, _ = self.subset(kind)
        c = self.element_coefficients(x, kind, geometry=geometry)
        return values_on_elements(sub, c, kind=kind, geometry=geometry, n_eval=n_eval, frame=frame)

    def modulus_at(self, x, y, *, chunk=4096):
        """Shear modulus of the material at points (x, y), from the element moduli.

        The element nearest to a point lies on the boundary of the point's region: the
        segment from the point to its nearest point on the mesh crosses no other element.
        The modulus is that element's mu_minus or mu_plus, by the side the point is on.
        When the nearest point is a node shared by several elements, the element whose
        direction from the node makes the smallest angle with the point is used (it bounds
        the angular sector the point is in, on the point's side of its line).

        Only elements whose conditions use the modulus ("h", "t", "t_local") are used:
        the moduli of "s", "u" and "u_local" elements do not enter `solve`, so they are
        not trusted (see `plot_mesh`). If the mesh has none, every element is used.
        A point on an element (within 1e-12 element lengths) takes its -n side, mu_minus,
        the side `solve` samples by default. Returns an array shaped like x.
        """
        if self.mu_minus is None or self.mu_plus is None:
            raise ValueError("the mesh has no moduli: Mesh(..., mu_minus=..., mu_plus=...)")
        use = np.ones(self.n_els, bool)
        if self.bc_type is not None:
            uses_mu = np.isin(self.bc_type, ("h", "t", "t_local")).any(axis=1)
            if uses_mu.any():
                use = uses_mu
        return self._side_value_at(self.mu_minus, self.mu_plus, use, x, y, chunk)

    def density_at(self, x, y, *, chunk=4096):
        """Density of the material at points (x, y), from the densities of the element sides (as
        `modulus_at`, using every element). Zero where the nearest side is void."""
        if self.density is None:
            raise ValueError("the mesh has no densities: Mesh(..., density=table)")
        return self._side_value_at(self.density["rho_minus"], self.density["rho_plus"], np.ones(self.n_els, bool),
                                   x, y, chunk)

    def _side_value_at(self, v_minus, v_plus, use, x, y, chunk=4096):
        """The value of the element side facing each point (see `modulus_at`)."""
        shape = np.shape(x)
        xo, yo = _obs(x, y)
        els = self.els
        idx = np.flatnonzero(use)
        x1, y1 = np.asarray(els.x1, float)[idx], np.asarray(els.y1, float)[idx]
        x2, y2 = np.asarray(els.x2, float)[idx], np.asarray(els.y2, float)[idx]
        nx, ny = np.asarray(els.x_normals, float)[idx], np.asarray(els.y_normals, float)[idx]
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        L = np.sqrt(L2)
        mm, mp = np.asarray(v_minus, float)[idx], np.asarray(v_plus, float)[idx]
        out = np.empty(xo.size)
        for s in range(0, xo.size, chunk):
            px, py = xo[s : s + chunk, None], yo[s : s + chunk, None]
            t = np.clip(((px - x1) * dx + (py - y1) * dy) / L2, 0.0, 1.0)
            qx, qy = x1 + t * dx, y1 + t * dy
            d = np.hypot(px - qx, py - qy)
            k = np.argmin(d, axis=1)
            r = np.arange(k.size)
            dmin = d[r, k]
            tie = d <= (dmin + 1e-12 * L.max())[:, None]
            for i in np.flatnonzero(tie.sum(axis=1) > 1):
                cand = np.flatnonzero(tie[i])
                # direction of each candidate element away from the shared nearest point
                ax_ = np.where(t[i, cand] > 0.5, -dx[cand], dx[cand]) / L[cand]
                ay_ = np.where(t[i, cand] > 0.5, -dy[cand], dy[cand]) / L[cand]
                vx, vy = px[i, 0] - qx[i, k[i]], py[i, 0] - qy[i, k[i]]
                k[i] = cand[np.argmax(ax_ * vx + ay_ * vy)]  # smallest angle
            side = (px[:, 0] - x1[k]) * nx[k] + (py[:, 0] - y1[k]) * ny[k]
            on = np.abs(side) <= 1e-12 * L[k]
            out[s : s + chunk] = np.where((side > 0) & ~on, mp[k], mm[k])
        return out.reshape(shape)


def get_kernels(x_obs, y_obs, mesh, *, geometry, mu=1.0, nu=None, use_numba=None):
    """Displacement and stress kernels of every source in a mesh.

    Parameters
    ----------
    x_obs, y_obs : array_like
        Observation coordinates (any shape; flattened).
    mesh : Mesh
        Elements, their source type (slip/force) and the basis for each type.
    geometry : {"antiplane", "planestrain"}
        Required.
    mu : float
        Reference shear modulus of the kernels (default 1; any value works).
        Heterogeneity is mesh data, not a kernel argument: every element lists the
        shear modulus on its -n and +n side (`Mesh(mu_minus=..., mu_plus=...)`), and
        `solve` imposes continuity of the true traction across interface ("h")
        elements through `interface_kappa`.
    nu : float
        Uniform Poisson's ratio; required for plane strain.
    use_numba : bool or None
        None (default): the numba-jitted kernels when numba is installed (unless the
        environment variable BEMCS_NUMBA=0); False: plain numpy, same formulas. The
        first numba call compiles (a few seconds, cached on disk afterwards).

    Returns
    -------
    U : ndarray
        planestrain: (n_obs, n_src, 2, 2) = [ux, uy] x [t, n];
        antiplane: (n_obs, n_src, 1) = [uz].
    S : ndarray
        planestrain: (n_obs, n_src, 3, 2) = [sxx, syy, sxy] x [t, n];
        antiplane: (n_obs, n_src, 2) = [sxz, syz].
    info : KernelInfo
        Meaning of every axis and source coefficient; `print(info)` summarizes.
        All slip coefficients come first, then all force coefficients.

    Notes
    -----
    Singularity cancellation. Each element's stress is singular at its end
    points; with slip and slip gradient continuous across a node, the singular
    parts of neighbouring elements cancel exactly only if the elements are
    co-planar. At a kink or triple junction the mesh geometry is only C0, so a
    weak (logarithmic) stress singularity remains, with a strength set by the
    angle between the neighbouring elements (the discrete curvature). The
    kernels are evaluated relative to the nearest element end point, so in
    float64 the cancellation holds to about 1e-16 L/d at a distance d from a
    node (L = element length).

    Points on an element. Stresses (and, for slip, displacements) jump across
    an element. For an observation point on an element (local ``|y|`` within
    rounding, <= 1e-12 of the element scale) the plane-strain kernels return the
    average of the two sides. To evaluate one side, offset the point along the
    element normal explicitly.
    """
    if not isinstance(mesh, Mesh):
        raise TypeError(
            "get_kernels takes a bemcs.Mesh; for one source type on bare els use "
            "get_slip_kernels / get_force_kernels"
        )
    use_numba = _check_numba(use_numba)
    _check_material(geometry, mu, nu)
    for k in mesh.kinds:  # check every block before computing any
        if use_numba and not _HAS_NUMBA_KERNEL[(geometry, k)]:
            raise NotImplementedError(f"no numba kernel for {geometry} {k}; use use_numba=False")

    U_blocks, S_blocks, infos = [], [], []
    for k in mesh.kinds:
        sub, idx, conn = mesh.subset(k)
        index = None
        if mesh.basis[k] in _PATCH_BASES:  # the patch layout is topology only: found once per mesh
            key = ("patch_index", k)
            if key not in mesh._cache:
                pi = patch_elements(sub, mesh.basis[k], conn, kind=k)
                mesh._cache[key] = np.arange(len(pi)) if conn is not None else pi
            index = mesh._cache[key]
        U, S, info = _source_kernels(
            k, x_obs, y_obs, sub, geometry, mu, nu, mesh.basis[k], conn, use_numba,
            transform=mesh.transform(k, geometry=geometry),
            transform_sparse=mesh._transform_sparse(k, geometry=geometry), index=index,
        )
        if mesh.basis[k] not in _PATCH_BASES or conn is None:
            info.src_index = idx[info.src_index]  # subset -> global element index
        U_blocks.append(U)
        S_blocks.append(S)
        infos.append(info)

    info = infos[0]
    info.basis = dict(mesh.basis)
    info.src_label = np.concatenate([i.src_label for i in infos])
    info.src_index = np.concatenate([i.src_index for i in infos])
    info.src_node = np.concatenate([i.src_node for i in infos])
    return np.concatenate(U_blocks, axis=1), np.concatenate(S_blocks, axis=1), info


# =============================================================================
# Plane-strain heterogeneous solver (hat slip + trapezoid force), notes/tasks.md 2.2
# =============================================================================


def plane_strain_compliance(sxx, syy, sxy, mu, nu):
    """Strains from stresses for isotropic plane strain (inverse Hooke's law).

    exx = ((1 - nu) sxx - nu syy) / (2 mu), eyy = ((1 - nu) syy - nu sxx) / (2 mu),
    exy = sxy / (2 mu); so exx + eyy = (1 - 2 nu)(sxx + syy) / (2 mu).
    """
    exx = ((1 - nu) * sxx - nu * syy) / (2 * mu)
    eyy = ((1 - nu) * syy - nu * sxx) / (2 * mu)
    exy = sxy / (2 * mu)
    return exx, eyy, exy


# =============================================================================
# Unified solver: mesh + boundary conditions -> coefficients
# =============================================================================


def uniform_background(stress, *, geometry, mu=None, nu=None, mu_medium=None):
    """A uniform remote (background) field for `solve` / `evaluate_fields`.

    stress : the true remote stress, (sxx, syy, sxy) in plane strain or (sxz, syz)
        in antiplane, in the material with shear modulus mu_medium (default mu, the
        reference modulus of the kernels).
    mu : float, optional
        Reference modulus of the kernels (default 1). Leave it out, as in `solve`, and
        give mu_medium: `solve` and `evaluate_fields` then take the reference modulus from
        the background (`bg.mu`).

    Returns a callable bg(x, y) -> dict of reference-medium fields (displacement and
    stress, keys as in `evaluate_fields`): the stress is stress * mu / mu_medium, so
    that the true stress in mu_medium is `stress`, and the displacement is the
    matching uniform strain times position (no rigid rotation). The total field of a
    solve with this background is background + BEM.
    """
    if mu is None and mu_medium is None:
        raise ValueError("uniform_background needs mu_medium, the shear modulus of the material "
                         "the remote stress acts in")
    mu = 1.0 if mu is None else mu
    _check_material(geometry, mu, nu)
    m = mu if mu_medium is None else float(mu_medium)
    S = np.asarray(stress, dtype=float) * mu / m
    if geometry == "antiplane":
        if S.shape != (2,):
            raise ValueError("antiplane background stress is (sxz, syz)")

        def bg(x, y):
            x, y = np.asarray(x, float), np.asarray(y, float)
            return {"uz": (S[0] * x + S[1] * y) / mu, "sxz": np.full(x.shape, S[0]),
                    "syz": np.full(x.shape, S[1])}

        bg.mu = mu
        return bg
    if S.shape != (3,):
        raise ValueError("plane-strain background stress is (sxx, syy, sxy)")
    exx, eyy, exy = plane_strain_compliance(S[0], S[1], S[2], mu, nu)

    def bg(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return {"ux": exx * x + exy * y, "uy": exy * x + eyy * y, "sxx": np.full(x.shape, S[0]),
                "syy": np.full(x.shape, S[1]), "sxy": np.full(x.shape, S[2])}

    bg.mu = mu
    return bg


def interface_kappa(mu_minus, mu_plus, side):
    """Exact interface coefficient kappa for a sharp jump in shear modulus.

    With uniform nu, the true traction t = mu C.n is continuous across the
    interface, so the equivalent line force in the reference medium (mu0) is
    F = mu0 t (1/mu_minus - 1/mu_plus). Sampling the reference traction
    (S_ref . n) on side `side` (-1: the -n side with modulus mu_minus, +1: the
    +n side) gives F = kappa (S_ref . n)_side with
    kappa = mu_side (1/mu_minus - 1/mu_plus), i.e. 1 - mu_minus/mu_plus on the
    -n side and mu_plus/mu_minus - 1 on the +n side.
    """
    mu_side = np.where(np.asarray(side) < 0, mu_minus, mu_plus)
    return mu_side * (1.0 / np.asarray(mu_minus) - 1.0 / np.asarray(mu_plus))


class CollocationProximityWarning(UserWarning):
    """A collocation point lies on or close to another element (not its own and not a
    neighbour sharing a node). The boundary condition is then sampled where that
    element's stress varies sharply, or takes two values (one on each side) when the
    point is on it: accuracy and conditioning degrade, and the answer depends on the
    mesh (notes/tasks.md, crossing cracks). Remedies: move a nearby node, or refine."""


def _overlapping_elements(els, rel_tol=1e-9):
    """Boolean (n, n): elements i and j overlap collinearly (both end points of one lie on
    the other's segment), e.g. a fault or crack on a material interface."""
    x1, y1 = np.asarray(els.x1, float), np.asarray(els.y1, float)
    x2, y2 = np.asarray(els.x2, float), np.asarray(els.y2, float)
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)

    def on(px, py):  # (n_points, n_segments): point on segment
        t = np.clip(((px[:, None] - x1) * dx + (py[:, None] - y1) * dy) / np.maximum(L**2, 1e-300), 0, 1)
        return np.hypot(px[:, None] - x1 - t * dx, py[:, None] - y1 - t * dy) < rel_tol * L

    both = on(x1, y1) & on(x2, y2)  # [i, j]: i lies on j
    out = both | both.T
    np.fill_diagonal(out, False)
    return out


def _close_points(els, px, py, own, Lref, tol, chunk=512):
    """Points within tol * Lref of an element that is not one of the point's own elements,
    does not share an end point with them, and does not overlap them collinearly.
    Returns (point index, other element, distance / Lref) arrays."""
    x1, y1 = np.asarray(els.x1, float), np.asarray(els.y1, float)
    x2, y2 = np.asarray(els.x2, float), np.asarray(els.y2, float)
    dx, dy = x2 - x1, y2 - y1
    L = np.hypot(dx, dy)
    eps = 1e-9 * (L.max() if len(L) else 1.0)
    overlap = _overlapping_elements(els)
    excluded = np.zeros((len(px), len(x1)), dtype=bool)
    for r, es in enumerate(own):
        for e in es:
            excluded[r, e] = True
            excluded[r] |= overlap[e]
            for xa, ya in ((x1[e], y1[e]), (x2[e], y2[e])):
                excluded[r] |= (np.hypot(x1 - xa, y1 - ya) < eps) | (np.hypot(x2 - xa, y2 - ya) < eps)
    out_r, out_j, out_d = [], [], []
    for start in range(0, len(px), chunk):
        sl = slice(start, start + chunk)
        qx, qy = np.asarray(px[sl])[:, None], np.asarray(py[sl])[:, None]
        t = np.clip(((qx - x1) * dx + (qy - y1) * dy) / np.maximum(L**2, 1e-300), 0.0, 1.0)
        d = np.hypot(qx - x1 - t * dx, qy - y1 - t * dy) / np.asarray(Lref[sl])[:, None]
        r, c = np.nonzero((d < tol) & ~excluded[sl])
        out_r.append(r + start)
        out_j.append(c)
        out_d.append(d[r, c])
    cat = lambda v, dt: np.concatenate(v).astype(dt) if v else np.zeros(0, dt)  # noqa: E731
    return cat(out_r, int), cat(out_j, int), cat(out_d, float)


def close_collocation_points(els, elements=None, *, tol=0.1, chunk=512):
    """Collocation points (element centres) within tol element lengths of another element.

    Parameters
    ----------
    els : standardized element geometry.
    elements : int array, optional
        Elements whose centre is a collocation point (default: all).
    tol : float
        Threshold as a fraction of the length L_i of the collocation element i.
        Measured: trouble starts at ~0.1 (tests/test_crossing_cracks.py).

    Returns
    -------
    dict of arrays, one entry per close pair, sorted by distance:
    "element" (i, the collocation element), "other" (j, the element it is close to),
    "distance" (distance from i's centre to segment j, divided by L_i).
    Elements sharing a node with i (neighbours along a fault, at kinks or at
    junctions), elements overlapping i collinearly (a fault or crack on an interface)
    and i itself are not reported.
    """
    idx = np.arange(len(els.x1)) if elements is None else np.asarray(elements, dtype=int).ravel()
    L = 2 * np.asarray(els.half_lengths, float)
    r, j, d = _close_points(els, np.asarray(els.x_centers)[idx], np.asarray(els.y_centers)[idx],
                            [[int(e)] for e in idx], L[idx], tol, chunk)
    res = {"element": idx[r], "other": j, "distance": d}
    order = np.argsort(res["distance"], kind="stable")
    return {k: v[order] for k, v in res.items()}


def mean_rule(n_q):
    """Points q (in (-1, 1), as s / w) and weights (sum 1) for the mean over an element of a field with log
    singularities at the element's ends: Gauss-Legendre on u in (0, 1) mapped by the quintic smoothstep
    s = u^3 (10 - 15 u + 6 u^2), whose Jacobian 30 u^2 (1 - u)^2 damps the end points."""
    gx, gw = np.polynomial.legendre.leggauss(n_q)
    u = (gx + 1) / 2
    return 2 * u ** 3 * (10 - 15 * u + 6 * u * u) - 1, gw * 30 * u * u * (1 - u) ** 2 / 2


H_MEAN_POINTS = 8  # quadrature points of the element-averaged interface rows (`assemble(h_rows="mean")`)
MEAN_REACH = 2.0  # element-mean rows within this many element lengths of a singular node (`_near_singular_nodes`)
_QUAD_FORCE_MEAN = np.array([1.0, 4.0, 1.0]) / 6  # mean over an element of N_0, N_1, N_2 (node values x1, mid, x2)


def _collocation_points(mesh):
    """The collocation points of `assemble`, in row order: dict of arrays "owner" (the
    element whose boundary condition and moduli the row uses), "x", "y", "nx", "ny",
    "sx", "sy" (unit normal and tangent), "L" (length scale for the offset), "kind",
    "local" (index of the
    owner within its kind's subset), and "own" (list of the point's own elements)."""
    rec = {k: [] for k in ("owner", "x", "y", "nx", "ny", "sx", "sy", "L", "kind", "local", "own")}
    els = mesh.els
    for k in mesh.kinds:
        sub, idx, conn = mesh.subset(k)
        b = mesh.basis[k]
        if b == "quadratic":
            local = np.setdiff1d(np.arange(len(idx)), tip_elements(sub))  # tips: clamped tapers
        elif b == "constant":
            local = np.arange(len(idx))
        else:
            local = patch_elements(sub, b, conn, kind=k)
        for le in local:
            e = int(idx[le])
            for key, v in (("owner", e), ("x", els.x_centers[e]), ("y", els.y_centers[e]),
                           ("nx", els.x_normals[e]), ("ny", els.y_normals[e]), ("sx", els.x_shears[e]),
                           ("sy", els.y_shears[e]), ("L", 2 * els.half_lengths[e]), ("kind", k),
                           ("local", int(le)), ("own", [e])):
                rec[key].append(v)
    return {key: (np.array(v) if key != "own" else v) for key, v in rec.items()}


def _collocation_elements(mesh):
    """Owner elements of the collocation points of `assemble` (global indices, in row
    order) and, per kind, (sub-mesh, global indices, connectivity, local owner indices)."""
    rec = _collocation_points(mesh)
    parts = {}
    for k in mesh.kinds:
        sub, idx, conn = mesh.subset(k)
        parts[k] = (sub, idx, conn, rec["local"][rec["kind"] == k] if len(rec["kind"]) else np.zeros(0, int))
    return rec["owner"].astype(int) if len(rec["owner"]) else np.zeros(0, int), parts


class OverlapRefinementWarning(UserWarning):
    """Where slip and force elements overlap (a fault or crack on a material interface),
    a slip node inside the overlap is not a force node, i.e. a slip element does not
    hold an integer number of force elements. Recommended: M >= 1 force elements per
    slip element, so that every slip node in the overlap is also a force node;
    otherwise oscillations or singular behaviour can creep into the solution. Not
    enforced."""


def overlap_refinement_issues(els, labels, tol=1e-9):
    """Slip nodes inside a slip/force overlap that are not force nodes: (k, 2) points."""
    labels = np.asarray(labels).astype(str)
    s, f = np.flatnonzero(labels == "s"), np.flatnonzero(labels == "f")
    co = coincident_force_elements(els, labels, tol)
    if len(co) == 0:
        return np.zeros((0, 2))
    fnodes = np.unique(np.r_[np.c_[els.x1[f], els.y1[f]], np.c_[els.x2[f], els.y2[f]]].astype(float), axis=0)
    L_max = 2 * np.max(np.asarray(els.half_lengths))
    snodes = np.unique(np.r_[np.c_[els.x1[s], els.y1[s]], np.c_[els.x2[s], els.y2[s]]].astype(float), axis=0)
    on_overlap = _on_slip(snodes, els, co, tol)  # slip nodes lying on an overlapping force element
    bad = []
    for p, inside in zip(snodes, on_overlap):
        if inside and np.hypot(fnodes[:, 0] - p[0], fnodes[:, 1] - p[1]).min() > tol * L_max:
            bad.append(p)
    return np.array(bad, dtype=float).reshape(-1, 2)


class HatConnectivityWarning(UserWarning):
    """Explicit slip-hat connectivity that does not match the mesh: missing hats, hats on tip
    elements, or a hat that does not span all neighbours of its centre (a triple junction
    needs the 4-column row; see `hat_connectivity_issues`)."""


class MeshPropertyWarning(UserWarning):
    """The material properties of a mesh are inconsistent (`bemcs.domain.property_issues`): element sides
    facing one material carry different values, a fault on a property jump has no interface on it, a
    traction boundary carries different rheology on its two sides, or a fault element is crossed near its
    centre by a viscosity contrast. The message names the elements and the fix; the mesh is not changed."""


class IrregularCurvedFaultWarning(UserWarning):
    """A curved fault with prescribed slip has neighbouring elements of different lengths (ratio above
    IRREGULAR_RATIO at a kink). Its plain slip values are then not the sampling of one smooth slip on the curve
    (each chord's centre sits inside the curve by its own sagitta), and the tractions on it do not converge as
    the mesh is refined. Fix: grade the element lengths smoothly along the fault, or give the slip values through
    `chord_slip` (notes/curved_faults_theory.md C.7). The mesh and the values are not changed."""


class ReorderedElementsWarning(UserWarning):
    """`Mesh.from_csv(reorder=True)` swapped the end points of some elements (x2 < x1), reversing
    their normals. Their minus / plus sides (mu_minus / mu_plus, rheology, density) were swapped
    with them, so the materials stay where they were. Boundary values and connectivity were not
    changed and follow the reversed element: for the same physics, negate antiplane "s", "t" and
    "t_local" values and plane-strain "t" (global) values; plane-strain "s" and "t_local" values are
    unchanged (both the jump and the local frame reverse). "u" / "u_local" are sampled on the -n side,
    which is now the other side; no change of value fixes that. Use reorder=False to keep the file's
    orientation."""


class MeshGapWarning(UserWarning):
    """Two element end points nearly coincide but are not identical. Topology (shared
    nodes, chains, closed loops, hats, trapezoids, continuity) uses exact node
    coordinates, so such a pair is treated as two open tips: slip and force taper to
    zero there. On a closed interface this turns the loop into an open chain and
    spoils the whole solution. Fix: make the coordinates identical in the mesh file
    (e.g. close a loop with x2 = roll(x1, -1)), or move them clearly apart."""


def node_gaps(els, rel_tol=1e-6):
    """Pairs of distinct end points closer than rel_tol times the shortest element
    length: (k, 2, 2) array of point pairs. Identical points (shared nodes) are fine."""
    from scipy.spatial import cKDTree

    pts = np.unique(np.r_[np.c_[els.x1, els.y1], np.c_[els.x2, els.y2]].astype(float), axis=0)
    if len(pts) < 2:
        return np.zeros((0, 2, 2))
    lmin = 2 * np.min(np.asarray(els.half_lengths))
    pairs = cKDTree(pts).query_pairs(rel_tol * lmin, output_type="ndarray")
    return pts[pairs] if len(pairs) else np.zeros((0, 2, 2))


class TrapezoidCrossingWarning(UserWarning):
    """A force trapezoid spans a node where a fault crosses the force chain. The
    stride then runs through the crossing and only one side of it gets a nearby
    collocation point. The interface force density steps at a crossing (in proportion
    to the slip gradient), so the lopsided layout misrepresents it and, in general,
    leaves a spurious net force whose far field (log r in antiplane) spreads the error
    through the whole solution. Fix: a connectivity that restarts the stride at the
    crossing (`Mesh.split_force_trapezoids`)."""


def _warn_trapezoids_across_crossings(mesh, tol=1e-9, stacklevel=3):
    if "force" not in mesh.kinds or mesh.basis["force"] != "trapezoid" or not len(mesh.fault_crossings):
        return
    restart = mesh.trapezoid_restart_points(tol)
    conn = mesh.connectivity["force"]
    if conn is None:
        sub, idx, _ = mesh.subset("force")
        conn = idx[trapezoid_connectivity(sub)]
    els = mesh.els
    f = mesh.elements("force")
    L = 2 * np.max(np.asarray(els.half_lengths)[f])
    bad = []
    for px, py in restart:
        at = [int(e) for e in f
              if min(np.hypot(els.x1[e] - px, els.y1[e] - py), np.hypot(els.x2[e] - px, els.y2[e] - py)) < tol * L]
        if len(at) == 2 and any(at[0] in row and at[1] in row for row in conn.tolist()):
            bad.append((px, py, at))
    if bad:
        shown = ", ".join(f"({px:.4g}, {py:.4g}) between elements {a} and {b}" for px, py, (a, b) in bad[:5])
        more = f", ... ({len(bad)} crossings)" if len(bad) > 5 else ""
        warnings.warn(
            f"force trapezoid(s) span fault crossing(s) or overlap end(s) at {shown}{more}: the trapezoid "
            "stride runs through a point where the force density changes regime (a fault crossing the "
            "interface, or the end of a stretch where slip and force elements coincide), so the force "
            "density there is poorly represented and the interface can carry a spurious net force. Fix the force connectivity so the stride restarts at the "
            "crossing: mesh.split_force_trapezoids() suggests one (save it as your connectivity file).",
            TrapezoidCrossingWarning,
            stacklevel=stacklevel,
        )


class PinnedForceWarning(UserWarning):
    """The force trapezoid layout leaves an interior node of a force chain uncovered: no
    patch is non-zero there, so the force density is pinned to zero at that node. This is
    what stride-2 trapezoids do in a segment between two break points (junctions, fault
    crossings, open ends) with an even number of elements: one node next to a break is
    left out. Measured (example_layered_medium.py, contact between layer junctions): 5x
    larger errors than with odd segments. Fix: an odd number of elements between break
    points (refining by a factor 3 keeps the parity), a connectivity that covers every
    interior node, or the force hats (the default)."""


def _warn_pinned_force_nodes(mesh, stacklevel=3):
    if "force" not in mesh.kinds or mesh.basis["force"] != "trapezoid":
        return
    sub, _, conn = mesh.subset("force")
    breaks = mesh.trapezoid_restart_points()
    # the pattern of non-zeros does not depend on the geometry
    T = trapezoid_coefficients(sub, conn, geometry="antiplane", breaks=breaks)
    covered = np.abs(T).max(axis=1) > 0  # per (element, ramp); ramp 0 = end node, 1 = start node
    L = 2 * np.max(np.asarray(sub.half_lengths))

    def is_break(p):
        return len(breaks) > 0 and np.hypot(breaks[:, 0] - p[0], breaks[:, 1] - p[1]).min() < 1e-9 * L

    at = {}
    for e in range(len(sub.x_centers)):
        ends = ((float(sub.x1[e]), float(sub.y1[e])), (float(sub.x2[e]), float(sub.y2[e])))
        for ramp, p in ((1, ends[0]), (0, ends[1])):
            other = ends[1] if ramp == 1 else ends[0]
            at.setdefault(p, []).append((2 * e + ramp, is_break(other)))
    # an uncovered interior node next to a break (next to a tapered tip it is harmless), or anywhere on a
    # closed loop (an odd loop without breaks: the stride-2 patches cannot wrap)
    closed_els = {int(e) for chain, closed in _chains(sub) if closed for e in chain}
    pinned = [p for p, rows in at.items() if len(rows) == 2 and not covered[[r for r, _ in rows]].any()
              and (any(b for _, b in rows) or all(r // 2 in closed_els for r, _ in rows))]
    if pinned:
        shown = ", ".join(f"({x:.4g}, {y:.4g})" for x, y in pinned[:5])
        more = f", ... ({len(pinned)} nodes)" if len(pinned) > 5 else ""
        warnings.warn(
            f"the force trapezoids leave interior node(s) {shown}{more} uncovered: the force density is "
            "pinned to zero there. This happens in a segment between two break points (junctions, fault "
            "crossings, open ends) with an even number of elements, and on a closed loop (no break points) "
            "with an odd number of elements. Use an odd number of elements between break points (refine by a "
            "factor 3 to keep it odd), an even number on a closed loop, a force connectivity that covers every "
            "interior node, or the force hats (the default). A pinned node on a smooth interface costs several "
            "per cent (a soft core in a disk: 4 to 7 %).",
            PinnedForceWarning,
            stacklevel=stacklevel,
        )


class CrossingRefinementWarning(UserWarning):
    """A fault crosses a material interface (a force chain with a modulus contrast) and
    the force elements there are not finer than the fault elements. At a crossing the
    interface force density jumps and varies steeply within about half a fault length.
    Force hats are cut at the crossing, so the jump itself is represented, but coarse
    force elements next to it under-resolve the steep variation; the error surfaces as a
    net force on the interface: a near-rigid offset of the displacement (growing like
    log L with the mesh extent) that stresses do not show. Measured with the older
    trapezoids (notes/tasks.md P2, plane strain, layer over a half-space, h = fault element
    length = 0.025): 1e-2 to 7e-2 with uniform elements, 2e-3 to 2e-2 with force elements
    4x finer within about one fault length of the crossing. Refinement is the user's choice; the warning does not change the mesh."""


def _warn_crossing_refinement(mesh, tol=1e-9, ratio=0.5, stacklevel=3):
    """Warn at true fault crossings (not overlap ends) of force chains with a contrast,
    where a neighbouring force element is longer than `ratio` times the neighbouring
    fault elements."""
    if "force" not in mesh.kinds or "slip" not in mesh.kinds or not len(mesh.fault_crossings):
        return
    els = mesh.els
    f, s = mesh.elements("force"), mesh.elements("slip")
    L = 2 * np.asarray(els.half_lengths)
    coincident = set(coincident_force_elements(els, mesh.labels, tol).tolist())
    scale = L[f].max()

    def touching(idx, px, py):
        return [int(e) for e in idx
                if min(np.hypot(els.x1[e] - px, els.y1[e] - py), np.hypot(els.x2[e] - px, els.y2[e] - py)) < tol * scale]

    bad = []
    for px, py in mesh.fault_crossings:
        fe = touching(f, px, py)
        if not fe or any(e in coincident for e in fe):
            continue  # an overlap end, not a crossing
        if mesh.mu_minus is not None and mesh.mu_plus is not None and np.allclose(
                mesh.mu_minus[fe], mesh.mu_plus[fe]):
            continue  # no contrast: the interface carries no force
        on = _on_slip(np.array([[px, py]]), els, s, tol)[0]
        se = touching(s, px, py) if on else []
        if not se:  # the crossing lies inside a slip element
            se = [int(e) for e in s if _on_slip(np.array([[px, py]]), els, np.array([e]), tol)[0]]
        if se and L[fe].max() > ratio * L[se].min():
            bad.append((px, py, L[fe].max(), L[se].min()))
    if bad:
        shown = ", ".join(f"({px:.4g}, {py:.4g}) [force {lf:.3g}, fault {ls:.3g}]" for px, py, lf, ls in bad[:5])
        more = f", ... ({len(bad)} crossings)" if len(bad) > 5 else ""
        warnings.warn(
            f"a fault crosses a material interface at {shown}{more}. The interface force density jumps at a "
            "crossing and varies steeply nearby; force elements as long as the fault elements resolve it only "
            "to first order, and the error shows up as a spurious net force on the interface (a near-rigid "
            "offset of the displacements, invisible in stresses). Recommended: force elements about 4x finer "
            "than the fault elements within about one fault length of each crossing (in plane strain this cut "
            "the error 3-6x, notes/tasks.md P2).",
            CrossingRefinementWarning,
            stacklevel=stacklevel,
        )


_U_TYPES, _T_TYPES = ("u", "u_local"), ("t", "t_local", "h")


def _needs_side(mesh, rec, colloc, tol=1e-9):
    """Boolean per collocation point: its rows sample a quantity that jumps there, so
    the point must move to side `side` (by dr element lengths along n).

    - Slip elements: displacement jumps (by the slip). The traction on the slip
      element's own plane is continuous, but the stress tensor is not (the stress along
      the element jumps with the slip gradient), so the traction on any other plane jumps.
    - Force elements: traction jumps (by the force density), displacement is continuous.

    So a point needs the side if it has
    - a displacement row ("u", "u_local") and lies on a slip element, or
    - a traction/interface row ("t", "t_local", "h") and lies on a force element (its
      own, or a coincident one), or on a slip element not parallel to its own element
      (e.g. a crack passing through another crack's collocation point).
    Otherwise the kernels are evaluated exactly on the element, where they take the
    continuous value. Prescribed-slip ("s") rows sample no kernel."""
    n = len(colloc)
    if n == 0 or mesh.bc_type is None:
        return np.ones(n, dtype=bool)
    els = mesh.els
    bc = mesh.bc_type[colloc]
    pts = np.c_[rec["x"], rec["y"]].astype(float)
    s_idx = mesh.elements("slip") if "slip" in mesh.kinds else np.zeros(0, dtype=int)
    f_idx = mesh.elements("force") if "force" in mesh.kinds else np.zeros(0, dtype=int)
    own_slip = mesh.labels[colloc] == "s"
    on_slip = own_slip | _on_slip(pts, els, s_idx, tol)
    on_force = ~own_slip | _on_slip(pts, els, f_idx, tol)
    # on a slip element at an angle to the point's own normal
    on_oblique = np.zeros(n, dtype=bool)
    t_rows = np.flatnonzero(np.isin(bc, _T_TYPES).any(axis=1))
    if len(t_rows) and len(s_idx):
        p = pts[t_rows]
        ax, ay = np.asarray(els.x1)[s_idx], np.asarray(els.y1)[s_idx]
        dx, dy = np.asarray(els.x2)[s_idx] - ax, np.asarray(els.y2)[s_idx] - ay
        L2 = dx**2 + dy**2
        tt = np.clip(((p[:, :1] - ax) * dx + (p[:, 1:] - ay) * dy) / L2, 0.0, 1.0)
        hit = np.hypot(p[:, :1] - ax - tt * dx, p[:, 1:] - ay - tt * dy) < tol * np.sqrt(L2)  # (n_t, n_s)
        dots = np.abs(np.asarray(els.x_normals)[s_idx] * rec["nx"][t_rows, None]
                      + np.asarray(els.y_normals)[s_idx] * rec["ny"][t_rows, None])
        on_oblique[t_rows] = (hit & (dots < 1 - 1e-9)).any(axis=1)
    has_u = np.isin(bc, _U_TYPES).any(axis=1)
    has_t = np.isin(bc, _T_TYPES).any(axis=1)
    return (has_u & on_slip) | (has_t & (on_force | on_oblique))


def _close_collocation_records(mesh, rec, tol):
    """Close pairs for the kernel-sampling collocation points `rec` (`_collocation_points`)."""
    if len(rec["owner"]) == 0:
        return {"element": np.zeros(0, int), "other": np.zeros(0, int), "distance": np.zeros(0),
                "x": np.zeros(0), "y": np.zeros(0)}
    owner = rec["owner"].astype(int)
    keep = np.ones(len(owner), bool) if mesh.bc_type is None else (mesh.bc_type[owner] != "s").any(axis=1)
    sel = np.flatnonzero(keep)
    r, j, d = _close_points(mesh.els, rec["x"][sel], rec["y"][sel], [rec["own"][q] for q in sel],
                            rec["L"][sel], tol)
    res = {"element": owner[sel][r], "other": j, "distance": d, "x": rec["x"][sel][r], "y": rec["y"][sel][r]}
    order = np.argsort(res["distance"], kind="stable")
    return {k: v[order] for k, v in res.items()}


def _warn_close_collocation(mesh, rec, tol, stacklevel=3):
    """Warn about collocation points close to other elements (rows that sample kernels)."""
    if tol is None or tol <= 0 or len(rec["owner"]) == 0:
        return
    close = _close_collocation_records(mesh, rec, tol)
    n = len(close["element"])
    if n == 0:
        return
    shown = ", ".join(
        f"{i} -> {j} ({d:.2g} L)"
        for i, j, d in list(zip(close["element"], close["other"], close["distance"]))[:8]
    )
    more = f", ... ({n} pairs)" if n > 8 else ""
    warnings.warn(
        f"collocation point(s) within {tol:g} element lengths of another element "
        f"(element -> other, distance): {shown}{more}. The boundary condition is sampled where "
        "the other element's stress varies sharply (or is two-valued, on it), so accuracy and "
        "conditioning degrade. Move a nearby node or refine; list all with "
        "bemcs.bemAssembly.close_collocation_points(mesh.els, ...) or "
        "mesh.close_collocation_points(). Silence with proximity_tol=None.",
        CollocationProximityWarning,
        stacklevel=stacklevel,
    )


# ----------------------------------------------------------------------------
# gravity (notes/viscoelastic_theory.md section 4): flat, plane strain
# ----------------------------------------------------------------------------


G_SI = 6.674e-11  # gravitational constant, SI units


def _check_gravity(gravity, geometry, mesh):
    r"""Validated gravity dict, or None (note 4.1, 5.6).

    - Flat: {"g": g}, acceleration g > 0 along -y.
    - Circular: {"center": (xc, yc), "g": g, "self_gravity": False, "G": 6.674e-11}, acceleration towards the
      centre. `g` is a number (uniform), a callable g(r), or "self": the field of the mesh densities,
      g(r) = 2 G m(r) / r with m(r) the mass per unit length inside radius r (circular layering about the
      centre). `self_gravity` adds the potential of the Eulerian surface mass of the density surfaces. `G`
      (gravitational constant, in the units of the mesh) is needed for "self" and for self-gravity.

    The returned dict carries "kind" ("flat" or "radial") and, for radial, "gfun" (the profile); it passes
    through unchanged when checked again."""
    if gravity is None:
        return None
    if geometry != "planestrain":
        raise ValueError("gravity applies to plane strain only (antiplane motion has no vertical component)")
    if mesh.density is None:
        raise ValueError("gravity needs the densities: Mesh(..., density=table) or Mesh.from_csv(..., "
                         "density='density.csv'), columns element, side, rho")
    gravity = dict(gravity)
    if "kind" in gravity:  # already checked
        return gravity
    if "center" not in gravity:
        unknown = set(gravity) - {"g", "gauge_length"}
        if unknown:
            raise ValueError(f"flat gravity takes 'g' (and 'gauge_length') only, along -y; got {sorted(unknown)}; "
                             "circular gravity needs 'center' (and optionally 'self_gravity', 'G')")
        g = gravity.get("g", np.nan)
        g = float(g) if not isinstance(g, str) and not callable(g) else np.nan
        if not (np.isfinite(g) and g > 0):
            raise ValueError("flat gravity needs 'g' > 0 (the acceleration, along -y)")
        return {"kind": "flat", "g": g, "gauge_length": _gauge_length(mesh, gravity.get("gauge_length"))}
    unknown = set(gravity) - {"center", "g", "self_gravity", "G", "gauge_length"}
    if unknown:
        raise ValueError(f"circular gravity keys: 'center', 'g', 'self_gravity', 'G', 'gauge_length'; got "
                         f"{sorted(unknown)}")
    xc, yc = (float(v) for v in gravity["center"])
    g = gravity.get("g", "self")
    self_gravity = bool(gravity.get("self_gravity", False))
    G = float(gravity.get("G", G_SI))
    if not (np.isfinite(G) and G > 0):
        raise ValueError("'G' (the gravitational constant) must be > 0")
    if isinstance(g, str):
        if g != "self":
            raise ValueError(f"'g' is a number, a callable g(r) or \"self\", got {g!r}")
        gfun = _self_gravity_profile(mesh, xc, yc, G)
    elif callable(g):
        gfun = g
    else:
        g0 = float(g)
        if not (np.isfinite(g0) and g0 > 0):
            raise ValueError("circular gravity needs 'g' > 0 (towards the centre), a callable or \"self\"")
        gfun = lambda r, g0=g0: np.full(np.shape(r), g0)  # noqa: E731
    return {"kind": "radial", "center": (xc, yc), "g": g, "gfun": gfun, "self_gravity": self_gravity, "G": G,
            "gauge_length": _gauge_length(mesh, gravity.get("gauge_length"))}


def _mesh_extent(mesh):
    """(centre x, centre y, diameter) of the bounding box of the mesh nodes."""
    els = mesh.els
    x, y = np.r_[els.x1, els.x2], np.r_[els.y1, els.y2]
    return 0.5 * (x.min() + x.max()), 0.5 * (y.min() + y.max()), float(np.hypot(np.ptp(x), np.ptp(y)))


def _gauge_length(mesh, value):
    r"""Reference length r0 of the logarithm in displacement kernels with gravity (default 10 x the mesh
    diameter). A source with a net force (or an edge dislocation) has u = a ln r + O(1) far away, defined up to
    a constant; gravity reads absolute displacements (Robin rows, self-gravity), and with the mesh unit as
    reference a truncated mesh gets a spurious growing mode (a downward net force lifts the surface beyond
    r = 1 and the buoyancy feeds it back). Stable once r0 is above about a quarter of the mesh extent."""
    if value is None:
        return 10.0 * _mesh_extent(mesh)[2]
    value = float(value)
    if not (np.isfinite(value) and value > 0):
        raise ValueError("'gauge_length' must be > 0")
    return value


def _scaled_els(els, s):
    out = _core.initialize_els()
    out.x1, out.y1, out.x2, out.y2 = (s * np.asarray(v, float) for v in (els.x1, els.y1, els.x2, els.y2))
    _core.standardize_els_geometry(out, reorder=False)
    return out


def _log_gauge(kernel_u, mesh, r0, p, s=4.0):
    """The shift ln(r0) a_j of every displacement column, a_j the coefficient of ln r in its far field.

    Kernels lose precision far from the mesh (cancellation in the slip and layer formulas), so a_j comes from
    scaling instead: every source family is homogeneous, U_s(s x) = s^p (U(x) + a ln s) for the geometry scaled
    by s (p = 0 for slip, whose displacement does not scale; p = 1 for force densities and the pressure
    layer). kernel_u(x, y, s) gives the displacements (n_pts, n_cols, ...) of the geometry scaled by s; p is a
    per-column array broadcast against them. Subtract the result from the kernels: ln r -> ln(r / r0)."""
    cx, cy, D = _mesh_extent(mesh)
    x = cx + D * np.array([0.37, -0.29, 0.61])  # a few points near the mesh, off its elements
    y = cy + D * np.array([0.53, 0.47, -0.41])
    U1, Us = kernel_u(x, y, 1.0), kernel_u(s * x, s * y, s)
    a = (Us / s ** p - U1) / np.log(s)
    return np.log(r0) * np.median(a, axis=0)


def _gauged_kernels(mesh, gravity, geometry, mu, nu, use_numba):
    """Cached gauge shift of `get_kernels` displacements for a mesh under gravity (None without)."""
    if gravity is None:
        return None
    key = ("log_gauge", geometry, float(mu), float(nu), gravity["gauge_length"])
    if key not in mesh._cache:
        kinds = mesh.kinds
        # force hats follow the topology (no connectivity rows); the scaled mesh rebuilds them
        conn = {k: mesh.patch_connectivity(k) for k in kinds
                if mesh.basis[k] in _PATCH_BASES and not (k == "force" and mesh.basis[k] == "hat")}
        lab = np.asarray(mesh.labels)
        scaled = {}

        def kernel_u(x, y, s):
            if s not in scaled:
                scaled[s] = mesh if s == 1.0 else Mesh(_scaled_els(mesh.els, s), labels=lab, basis=dict(mesh.basis),
                                                     connectivity=conn, bc_type=mesh.bc_type,
                                                     slip_gradient_frame=mesh._slip_gradient_frame())
            return get_kernels(x, y, scaled[s], geometry=geometry, mu=mu, nu=nu, use_numba=use_numba)[0]
        pe = 1 if geometry == "antiplane" else 2
        p = np.concatenate([np.full(mesh.n_src(k), 0.0 if k == "slip" else 1.0) for k in kinds])
        p = p.reshape((1, -1) + (1,) * (2 if pe == 2 else 1))
        mesh._cache[key] = _log_gauge(kernel_u, mesh, gravity["gauge_length"], p)
    return mesh._cache[key]


def _self_gravity_profile(mesh, xc, yc, G, n_r=2000, n_rays=8):
    """g(r) = 2 G m(r) / r of the mesh densities about (xc, yc): the density is sampled along rays (averaged
    over them), m(r) = integral of 2 pi r rho, constant beyond the mesh."""
    els = mesh.els
    rmax = float(np.max(np.hypot(np.r_[els.x1, els.x2] - xc, np.r_[els.y1, els.y2] - yc)))
    r = np.linspace(0.0, rmax, n_r + 1)
    rm = 0.5 * (r[1:] + r[:-1])
    th = (np.arange(n_rays) + 0.5) * 2 * np.pi / n_rays
    rho = mesh.density_at((xc + rm[:, None] * np.cos(th)).ravel(),
                          (yc + rm[:, None] * np.sin(th)).ravel()).reshape(len(rm), n_rays).mean(axis=1)
    m = np.r_[0.0, np.cumsum(2 * np.pi * rm * rho * np.diff(r))]

    def gfun(rr):
        rr = np.asarray(rr, float)
        mm = np.interp(rr, r, m)  # m(rmax) beyond the mesh
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(rr > 0, 2 * G * mm / np.where(rr > 0, rr, 1.0), 0.0)
    return gfun


def _gravity_field(gravity, x, y):
    """(g, ex, ey) at points: the acceleration magnitude and the unit vector e (up, or radial out): gravity
    is -g e."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if gravity["kind"] == "flat":
        return np.full(x.shape, gravity["g"]), np.zeros(x.shape), np.ones(x.shape)
    xc, yc = gravity["center"]
    dx, dy = x - xc, y - yc
    r = np.hypot(dx, dy)
    rs = np.where(r > 0, r, 1.0)
    return np.asarray(gravity["gfun"](r), float) * np.ones(x.shape), dx / rs, dy / rs


def _self_gravity_setup(mesh, gravity, dr=1e-9):
    r"""Geometry of the self-gravity potential (note 4.4), or None when it is off.

    phi_1(x) = 2 G \oint sigma_m ln|x - xi| ds with the Eulerian surface mass sigma_m = -[rho u_n] on the
    density surfaces: elements whose sides differ in density. A fault inside uniform density carries none, even
    when it opens: its gravity law (no sigma' jump, note 4.2) treats the gap as filled with the surrounding
    material at its hydrostatic pressure. sigma_m is sampled at the element centres on both faces (offset dr L) and carried on linear ramps
    (trapezoids) whose node values are the mean of the centre values of the elements of the same surface
    (the same pair of densities) meeting there, so the layer has no jumps at nodes. The neglected volume
    density change -rho div u (note 4.6) enters only through its total, which mass conservation sets to minus
    the total surface mass: a point mass at the centre, so phi_1 has no logarithmic tail (and no dependence on
    the length unit).

    Returns a dict: "elements", the centre points "xm", "ym", "xp", "yp" (- and + faces), "rho_m", "rho_p",
    "nx", "ny", "Q" (ramp node values from centre values) and "phi(x, y)" giving the (n_obs, n_d) map from the
    centre values of sigma_m to phi_1."""
    if gravity is None or gravity["kind"] != "radial" or not gravity["self_gravity"]:
        return None
    rm, rp = np.asarray(mesh.density["rho_minus"], float), np.asarray(mesh.density["rho_plus"], float)
    d = np.flatnonzero(~np.isclose(rm, rp, rtol=1e-12, atol=0))
    if not len(d):
        return None
    els = mesh.els
    xc, yc = np.asarray(els.x_centers, float)[d], np.asarray(els.y_centers, float)[d]
    nx, ny = np.asarray(els.x_normals, float)[d], np.asarray(els.y_normals, float)[d]
    off = dr * np.asarray(els.lengths, float)[d]
    key = {}
    for k, e in enumerate(d):
        grp = (round(min(rm[e], rp[e]), 12), round(max(rm[e], rp[e]), 12))
        for p in ((els.x2[e], els.y2[e]), (els.x1[e], els.y1[e])):
            key.setdefault((round(float(p[0]), 10), round(float(p[1]), 10), grp), []).append(k)
    Q = np.zeros((2 * len(d), len(d)))
    for k, e in enumerate(d):
        grp = (round(min(rm[e], rp[e]), 12), round(max(rm[e], rp[e]), 12))
        for j, p in enumerate(((els.x2[e], els.y2[e]), (els.x1[e], els.y1[e]))):
            nb = key[(round(float(p[0]), 10), round(float(p[1]), 10), grp)]
            Q[2 * k + j, nb] += 1.0 / len(nb)
    sub = _subset_els(els, d)
    G = gravity["G"]
    cx, cy = gravity["center"]
    mass = np.repeat(0.5 * np.asarray(els.lengths, float)[d], 2) @ Q  # total surface mass per centre value

    def phi(x, y):
        from .pressure_layer import laplace_element_integrals
        x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
        SL, _ = laplace_element_integrals(x, y, sub)  # integral of ramp * (-ln r / 2 pi)
        r = np.maximum(np.hypot(x - cx, y - cy), 1e-300)
        # the volume density change -rho div u is neglected with its weight (note 4.6), except its total, minus
        # the surface mass: placed at the centre, so the anomaly is zero and phi_1 has no logarithmic tail
        return -4 * np.pi * G * SL @ Q - 2 * G * np.log(r)[:, None] * mass[None, :]
    return {"elements": d, "xm": xc - off * nx, "ym": yc - off * ny, "xp": xc + off * nx, "yp": yc + off * ny,
            "rho_m": rm[d], "rho_p": rp[d], "nx": nx, "ny": ny, "Q": Q, "phi": phi}


def _surface_mass(sg, Um, Up):
    """Centre values of sigma_m = -(rho_+ u_n+ - rho_- u_n-) from displacement kernels on the two faces,
    shaped (n_d, n_src, 2, ...) with the displacement component on axis 2: returns (n_d, n_src * ...)."""
    n = Um.shape[0]

    def un(K):
        return sg["nx"][:, None] * K[:, :, 0].reshape(n, -1) + sg["ny"][:, None] * K[:, :, 1].reshape(n, -1)
    return -(sg["rho_p"][:, None] * un(Up) - sg["rho_m"][:, None] * un(Um))


def _chi_rows(field, U, phi=None, sigma=None):
    """g u_e + phi_1 per point (the modified-stress offset chi divided by the density), from displacement
    kernels U shaped (n_pts, n_src, 2, ...); field = (g, ex, ey) at the points, phi the (n_pts, n_d) map of
    `_self_gravity_setup` at those points and sigma the surface mass rows of the same sources."""
    g, ex, ey = field
    n = U.shape[0]
    out = g[:, None] * (ex[:, None] * U[:, :, 0].reshape(n, -1) + ey[:, None] * U[:, :, 1].reshape(n, -1))
    if phi is not None and sigma is not None:
        out = out + phi @ sigma
    return out


class GravityGeometryWarning(UserWarning):
    """Flat gravity assumes a hydrostatic background, which needs level (horizontal) density boundaries. A
    density interface that ends at a bare tip implies a vertical density step at its end, and a steep density
    boundary whose normal traction is free cannot carry the background pressure difference: neither is
    hydrostatic, and the solution near them (and, through the truncation, far from them) reflects that
    inconsistent background. Close density interfaces on other elements (a wall, the free surface) and keep
    density boundaries level, or support steep ones with a normal displacement condition."""


class GravityInstabilityWarning(GravityGeometryWarning):
    """A density surface with the denser material above it (flat: over the -y side; circular: outside): an
    inverted density step, potentially Rayleigh-Taylor unstable. Elastic solves are fine. When the material on
    both sides can flow, the step overturns once it relaxes, and a viscoelastic operator grows there; that growth
    is physical. An elastic layer above can hold the step at the wavelengths a bounded mesh allows (a dense
    elastic lid over a Maxwell layer in a closed tank has no growing mode): `check_stability` /
    `np.linalg.eigvals(operator.A)` says which."""


def _warn_inverted_density(mesh, gravity, stacklevel):
    """GravityInstabilityWarning for density surfaces whose upper (outer) side is denser; True if any."""
    rm, rp = np.asarray(mesh.density["rho_minus"], float), np.asarray(mesh.density["rho_plus"], float)
    els = mesh.els
    _, ex, ey = _gravity_field(gravity, els.x_centers, els.y_centers)
    ne = ex * np.asarray(els.x_normals) + ey * np.asarray(els.y_normals)
    up, low = np.where(ne > 0, rp, rm), np.where(ne > 0, rm, rp)  # the side the normal points to is "up"
    _, robin, _, drho = _gravity_roles(mesh)
    free = (drho != 0) | (robin != 0)  # surfaces that move with the density step (held boundaries cannot overturn)
    bad = np.flatnonzero(free & (np.abs(ne) > 0.2) & (up > low * (1 + 1e-9) + 1e-300))
    if len(bad):
        warnings.warn(f"density surface element(s) {bad[:10].tolist()}{' ...' if len(bad) > 10 else ''} have the "
                      "denser material above them (inverted density): potentially Rayleigh-Taylor unstable. Elastic "
                      "responses are fine. Once the viscous material relaxes, a viscoelastic operator grows there "
                      "unless an elastic layer above holds the step (the operator's eigenvalues say which); such "
                      "growth is physical.", GravityInstabilityWarning, stacklevel=stacklevel + 1)
    return bool(len(bad))


def _warn_gravity_geometry(mesh, gravity, stacklevel):
    """GravityGeometryWarning for bare density-interface tips, density boundaries that are not level (flat) or
    not circular about the centre (radial) and free, a centre outside material, and self-gravity on an
    unbounded material region."""
    _, robin, _, drho = _gravity_roles(mesh)
    els = mesh.els
    dom = mesh.domain(geometry="planestrain")
    xy, edges = dom.graph
    deg = {}
    for a, b in {(min(a, b), max(a, b)) for a, b, _ in edges}:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    vid = {(float(x), float(y)): k for k, (x, y) in enumerate(xy)}
    tips = []
    for e in np.flatnonzero(drho != 0):
        for p in ((float(els.x1[e]), float(els.y1[e])), (float(els.x2[e]), float(els.y2[e]))):
            if deg.get(vid.get(p), 0) == 1:
                tips.append((int(e), p))
    steep_cut = np.cos(np.deg2rad(30.0))
    normal_free = np.array([(bc[1] == "t_local") or (bc[0] == "t" and bc[1] == "t") or bc[1] == "t"
                            for bc in mesh.bc_type])
    _, ex, ey = _gravity_field(gravity, els.x_centers, els.y_centers)
    cos_ne = np.abs(ex * np.asarray(els.x_normals) + ey * np.asarray(els.y_normals))
    steep = np.flatnonzero((cos_ne < steep_cut) & ((drho != 0) | ((robin != 0) & normal_free)))
    radial = gravity["kind"] == "radial"
    if radial:
        xc, yc = gravity["center"]
        if mesh.density_at(np.array([xc]), np.array([yc]))[0] <= 0:
            warnings.warn(f"the gravity centre ({xc:.4g}, {yc:.4g}) is not inside material: a radial background "
                          "field is hydrostatic only for a body layered in circles about its centre, which should "
                          "lie inside a bounded material region.", GravityGeometryWarning, stacklevel=stacklevel + 1)
        if isinstance(gravity["g"], str):  # "self": the profile assumes circular layering
            off = np.flatnonzero((cos_ne < np.cos(np.deg2rad(10.0))) & ((drho != 0) | (robin != 0))
                                 & ~np.isin(np.arange(mesh.n_els), steep))
            if len(off):
                warnings.warn(f"g='self' assumes density boundaries that are circles about the centre; element(s) "
                              f"{off[:10].tolist()} deviate from that by more than 10 degrees, so the profile g(r) "
                              "of the mesh densities is not their field. Give g(r) explicitly or centre the circles.",
                              GravityGeometryWarning, stacklevel=stacklevel + 1)
        if gravity["self_gravity"]:
            dom = mesh.domain(geometry="planestrain")
            unb = {r.index for r in dom.regions if not r.bounded}
            dens = False
            for (e, sd), r in dom.region_of.items():
                if r in unb and (mesh.density["rho_minus"][e] if sd < 0 else mesh.density["rho_plus"][e]) > 0:
                    dens = True
                    break
            if dens:
                warnings.warn("self-gravity on an unbounded material region: the truncated mesh does not conserve "
                              "the anomalous mass, so the logarithmic potential has a spurious far-field part "
                              "(note 4.3). Close the body, or switch self-gravity off.", GravityGeometryWarning,
                              stacklevel=stacklevel + 1)
    rm, rp = mesh.density["rho_minus"], mesh.density["rho_plus"]
    is_s = np.asarray(mesh.labels) == "s"
    has_s = np.isin(mesh.bc_type, ("s",)).any(axis=1)
    equal = np.isclose(rm, rp, rtol=1e-12, atol=0) & (rm > 0)
    boundary_equal = np.flatnonzero(is_s & ~has_s & equal & ~_same_region_both_sides(mesh))
    if len(boundary_equal):
        warnings.warn(f"boundary element(s) {boundary_equal[:10].tolist()}{' ...' if len(boundary_equal) > 10 else ''} "
                      "have the same non-zero density on both sides: they get no gravity term (no density contrast, "
                      "no restoring force). If their outside is empty, list only the material side in the density "
                      "file (sides not listed are void); for an ocean give its density. A crack that cuts a body in "
                      "two is not treated as a crack here.", GravityGeometryWarning, stacklevel=stacklevel + 1)
    one_sided = np.flatnonzero(is_s & has_s & ((rm > 0) != (rp > 0)))
    if len(one_sided):
        warnings.warn(f"prescribed-slip element(s) {one_sided[:10].tolist()} have density on one side only: gravity "
                      "adds no term there (a slip element is either inside uniform material, with no term, or a traction boundary).",
                      GravityGeometryWarning,
                      stacklevel=stacklevel + 1)
    if tips:
        shown = ", ".join(f"element {e} at ({p[0]:.4g}, {p[1]:.4g})" for e, p in tips[:4])
        warnings.warn(f"density interface(s) end at a bare tip: {shown}{' ...' if len(tips) > 4 else ''}. Gravity "
                      "assumes a hydrostatic background with level (or, radial, circular) density boundaries; a bare "
                      "end implies a density step along the gravity direction there, which is not hydrostatic, and "
                      "the truncated solution can drift near it. "
                      "Close the interface on other elements (walls, the surface).", GravityGeometryWarning,
                      stacklevel=stacklevel + 1)
    if len(steep):
        what = "circles about the centre" if radial else "level"
        warnings.warn(f"density boundary element(s) {steep[:10].tolist()}{' ...' if len(steep) > 10 else ''} are more "
                      f"than 30 degrees from {what}, with a free normal traction. Gravity assumes a hydrostatic "
                      f"background with density boundaries normal to gravity ({what}); such a free boundary cannot "
                      "carry the background pressure difference. Keep density boundaries normal to gravity, or "
                      "support these with a normal displacement condition.",
                      GravityGeometryWarning, stacklevel=stacklevel + 1)


def _same_region_both_sides(mesh):
    """Per element: its two sides face the same region of `mesh.domain` (a crack or a fault inside a body)."""
    dom = mesh.domain(geometry="planestrain")
    return np.array([dom.region_of.get((e, -1), -1) == dom.region_of.get((e, 1), -2) for e in range(mesh.n_els)])


def _gravity_roles(mesh):
    """Per element: the density of slip elements inside uniform material (prescribed-slip faults, and traction
    or displacement elements with equal non-zero density whose two sides face the same region: a crack in a
    body), the Robin coefficient and the side whose displacement it uses for traction elements between
    different densities, and the density jump of force elements.

    Slip elements inside uniform material carry no gravity term (note 4.2): the faces of a fault meet material
    from a depth that differs by the slip, whose prestress difference rho g s_e cancels the jump of
    rho g u_e, so sigma' is continuous. A crack is treated the same way (filled at the hydrostatic pressure of
    its surroundings). Their density is still returned (used to classify elements). A boundary between
    regions with equal densities on both sides gets nothing: it has no
    density contrast (`_warn_gravity_geometry` flags it, since its outside is usually meant to be void or an
    ocean)."""
    rm, rp = mesh.density["rho_minus"], mesh.density["rho_plus"]
    n = mesh.n_els
    fault_rho = np.zeros(n)
    robin = np.zeros(n)
    robin_side = np.zeros(n, int)
    is_s = np.asarray(mesh.labels) == "s"
    is_t = np.isin(mesh.bc_type, ("t", "t_local")).any(axis=1)
    equal = np.isclose(rm, rp, rtol=1e-12, atol=0)
    has_s = np.isin(mesh.bc_type, ("s",)).any(axis=1)
    interior = is_s & equal & (rm > 0) & (has_s | _same_region_both_sides(mesh))
    fault_rho[interior] = rm[interior]
    bad = np.flatnonzero(is_s & ~is_t & ~equal & (rm > 0) & (rp > 0))
    if len(bad):
        raise NotImplementedError(
            f"slip element(s) {bad[:10].tolist()} have different densities on their two sides: a fault on a density "
            "interface needs the gravity term of the interface as well, which is not implemented")
    t_jump = is_s & is_t & ~equal
    m_side = np.where(rm >= rp, -1, 1)
    robin[t_jump] = np.abs(rm - rp)[t_jump]  # material side minus the other (void, ocean)
    robin_side[t_jump] = m_side[t_jump]
    drho = np.where(np.asarray(mesh.labels) == "f", rp - rm, 0.0)
    return fault_rho, robin, robin_side, drho


def assemble(mesh, *, geometry, mu=None, nu=None, side=-1, dr=1e-9, use_numba=None,
             proximity_tol=0.1, background=None, _stacklevel=3, _row_type=None, gravity=None,
             _robin=True, h_rows=None, t_rows="mean", _kernels=None):
    """Linear system A x = b for a mesh with boundary conditions (see `solve`).

    `t_rows`: the same for traction rows ("t", "t_local") on slip elements (the kink log terms of a slip layer on a
    polygon are the same; measured by the testing session on an elastic disk: second order with means, first at the
    centres).
    `h_rows`: None (default) is "mean" for force hats and "point" for trapezoids (centre collocation, the only rule
    they have; "mean" or "all" with trapezoids raises). For force hats: "mean" imposes each interface row as the mean over its element,
    mean(F - kappa t) = 0 (`mean_rule`, H_MEAN_POINTS points); "point" at the element centre. On a polygon a
    continuous force density leaves a log-singular stress at every kink of angle theta ~ h; at a midpoint these sum
    to an O(h) traction error (2 theta (1 - ln 2) per element) that the 'h' row multiplies by the contrast, while
    their mean over the element is exact (notes/quadratic_forces_theory.md section Q.3). Straight interfaces are unaffected.

    Returns (A, b, rows) with rows a dict of per-row arrays: element, component,
    type ("s", "u", "u_local", "t", "t_local", "h" or "continuity").

    `_row_type` (internal, used by `ViscoelasticOperator`): treat every collocation row as
    this type, e.g. "t" gives the true-traction operator at every collocation point (no
    continuity rows); the points are sampled as for the mesh's own boundary conditions.

    `gravity` (plane strain, `solve`): flat {"g": g} along -y, or circular {"center": ..., "g": ...,
    "self_gravity": ...} (`_check_gravity`), with the densities of the mesh.

    `_kernels` (internal): a dict shared by calls on the same mesh and material (the two assemblies of a
    viscoelastic operator sample the same points), so each set of points is evaluated once. The caller drops it.
    """
    use_numba = _check_numba(use_numba)
    mu = _reference_mu(mu, background)
    _check_material(geometry, mu, nu)

    def kernels(px_, py_):
        """(U, S) of `get_kernels` at the points, through the shared cache when one is given (read-only)."""
        if _kernels is None:
            return get_kernels(px_, py_, mesh, geometry=geometry, mu=mu, nu=nu, use_numba=use_numba)[:2]
        px_, py_ = np.ascontiguousarray(px_, float), np.ascontiguousarray(py_, float)
        key = (id(mesh), geometry, float(mu), nu, use_numba, px_.shape, px_.tobytes(), py_.tobytes())
        if key not in _kernels:
            _kernels[key] = get_kernels(px_, py_, mesh, geometry=geometry, mu=mu, nu=nu, use_numba=use_numba)[:2]
        return _kernels[key]

    if mesh.bc_type is None:
        raise ValueError("mesh has no bc_type")
    if mesh.mu_minus is None or mesh.mu_plus is None:
        raise ValueError(
            "solve needs the shear modulus on both sides of every element: "
            "Mesh(..., mu_minus=..., mu_plus=...) (equal values for a homogeneous medium)"
        )
    if side not in (-1, 1):
        raise ValueError("side must be -1 (sample the -n side) or +1")
    els = mesh.els
    pe = 1 if geometry == "antiplane" else 2
    n_cols = mesh.n_columns(geometry=geometry)
    if "slip" in mesh.kinds and mesh.basis["slip"] not in ("quadratic", "hat", "constant"):
        raise ValueError(f"slip basis {mesh.basis['slip']!r} is not supported by solve")
    if "force" in mesh.kinds and mesh.basis["force"] not in ("hat", "trapezoid"):
        raise ValueError("solve uses the force hats (the default, Mesh(basis={'force': 'hat'})); the older "
                         "'trapezoid' basis is still accepted")

    # collocation points and the operators giving slip / force density there
    rec = _collocation_points(mesh)
    colloc = rec["owner"].astype(int) if len(rec["owner"]) else np.zeros(0, int)
    # warnings point at the caller of assemble, or of solve (_stacklevel=4)
    _warn_close_collocation(mesh, rec, proximity_tol, stacklevel=_stacklevel)
    _warn_trapezoids_across_crossings(mesh, stacklevel=_stacklevel)
    _warn_crossing_refinement(mesh, stacklevel=_stacklevel)
    _warn_pinned_force_nodes(mesh, stacklevel=_stacklevel)
    ops = []  # per collocation point: (pe, n_cols) slip / force density, local frame
    cache = {}
    for i_pt in range(len(colloc)):
        k, le = rec["kind"][i_pt], int(rec["local"][i_pt])
        if k not in cache:
            sub, idx, conn = mesh.subset(k)
            T = mesh.transform(k, geometry=geometry)
            T = T if geometry == "antiplane" else T.reshape(T.shape[0] * 2, -1)
            # the node matrix is block diagonal: only the owner element's block (and its rows of T) enter
            if k == "slip":
                Bk = _node_blocks(sub, lambda e, sub=sub: _slip_at_nodes(sub, e), geometry, "local")
            elif mesh.basis[k] in _QUADRATIC_FORCE:
                Bk = None  # the identity in the local frame: the element's own node values
            else:
                Bk = _node_blocks(sub, lambda e: _FORCE_AT_NODES, geometry, "local")
            cache[k] = (sub, T, Bk, mesh.columns(k, geometry=geometry))
        sub, T, Bk, cols = cache[k]
        op = np.zeros((pe, n_cols))
        if Bk is None:  # quadratic force: centre node (3 per element), local frame
            op[:, cols] = T[pe * (3 * le + 1) : pe * (3 * le + 2)]
        elif k == "slip":  # centre node (3 per element), local frame
            nb = Bk.shape[2]
            op[:, cols] = Bk[le, pe : 2 * pe] @ T[nb * le : nb * (le + 1)]
        else:  # trapezoids: force density at the element centre, local frame
            nb = Bk.shape[2]
            op[:, cols] = (0.5 * (Bk[le, :pe] + Bk[le, pe : 2 * pe])) @ T[nb * le : nb * (le + 1)]
        ops.append(op)

    # kernels at the collocation points, offset to the sampled side
    L = rec["L"] if len(colloc) else np.zeros(0)
    nx, ny = (rec["nx"], rec["ny"]) if len(colloc) else (np.zeros(0), np.zeros(0))
    sx, sy = (rec["sx"], rec["sy"]) if len(colloc) else (np.zeros(0), np.zeros(0))
    off = dr * L * _needs_side(mesh, rec, colloc)
    xo = (rec["x"] + side * off * nx) if len(colloc) else np.zeros(0)
    yo = (rec["y"] + side * off * ny) if len(colloc) else np.zeros(0)
    U, S = kernels(xo, yo)
    gravity = _check_gravity(gravity, geometry, mesh)
    gshift = _gauged_kernels(mesh, gravity, geometry, mu, nu, use_numba)
    if gshift is not None:
        U = U - gshift[None]
    if gravity is not None:
        _, robin, robin_side, drho = _gravity_roles(mesh)
        # Robin rows read the vertical (radial) displacement on the material side
        rs = robin_side[colloc] if len(colloc) else np.zeros(0, int)
        roff = np.where(rs != 0, dr * L, 0.0) if len(colloc) else np.zeros(0)
        rx, ry = (rec["x"] + rs * roff * nx, rec["y"] + rs * roff * ny) if len(colloc) else (xo, yo)
        Ur = kernels(rx, ry)[0] - gshift[None]
        sg = _self_gravity_setup(mesh, gravity, dr)
        phi_h = phi_r = sigma = None
        if sg is not None:  # the surface mass of every source column, from the displacement on both faces
            Uc = []
            for px_, py_ in ((sg["xm"], sg["ym"]), (sg["xp"], sg["yp"])):
                Uc.append(kernels(px_, py_)[0] - gshift[None])
            sigma = _surface_mass(sg, *Uc)
            phi_h, phi_r = sg["phi"](xo, yo), sg["phi"](rx, ry)
        field_h, field_r = _gravity_field(gravity, xo, yo), _gravity_field(gravity, rx, ry)
        chi_h = _chi_rows(field_h, U, phi_h, sigma)  # g u_e + phi_1 at the sampled points (interface rows)
        chi_r = _chi_rows(field_r, Ur, phi_r, sigma)  # and at the Robin points
        if background is not None:
            def _bg_u(px_, py_):
                f = background(px_, py_)
                return np.stack([np.asarray(f["ux"], float) * np.ones(len(px_)),
                                 np.asarray(f["uy"], float) * np.ones(len(px_))], axis=1)[:, None, :]
            sig_bg = _surface_mass(sg, _bg_u(sg["xm"], sg["ym"]), _bg_u(sg["xp"], sg["yp"])) if sg is not None else None
            chi_bg_h = _chi_rows(field_h, _bg_u(xo, yo), phi_h, sig_bg)[:, 0]
            chi_bg_r = _chi_rows(field_r, _bg_u(rx, ry), phi_r, sig_bg)[:, 0]
    Tg = traction_kernels(S, nx, ny)  # reference traction, global
    Tl = traction_kernels(S, nx, ny, sx, sy) if pe == 2 else Tg
    # element-averaged rows: on a polygon the stress of a continuous layer (force or slip) has a log term at every
    # kink; its sum is O(h) at element midpoints and exact as a mean over the element (notes/quadratic_forces_theory.md
    # Q.3). Interface rows of force hats (h_rows) and traction rows of slip elements (t_rows) are imposed as means.
    # With _row_type="t" (the traction states of `ViscoelasticOperator`) the same points read the same mean.
    # "mean" (default) averages only the rows within MEAN_REACH element lengths of a singular node (a kink, junction,
    # tip or crossing: where the log terms live); on straight runs the centre collocation is kept (superconvergent,
    # and consistent with traction loads given at the centres); "all" averages every row; "point" none.
    h_mean = t_mean = None
    h_rows = _resolve_h_rows(mesh, h_rows)
    for name, val in (("h_rows", h_rows), ("t_rows", t_rows)):
        if val not in ("mean", "all", "point"):
            raise ValueError(f"{name} must be 'mean', 'all' or 'point', got {val!r}")
    if _row_type is None:
        _warn_point_rows(mesh, rec, colloc, h_rows, t_rows, stacklevel=_stacklevel)
        if geometry == "planestrain":
            _warn_irregular_curved_faults(mesh, stacklevel=_stacklevel)
    kq = kernels
    if (h_rows != "point" and _row_type in (None, "t") and "force" in mesh.kinds
            and mesh.basis["force"] in _QUADRATIC_FORCE and len(colloc)):
        ih = np.flatnonzero((rec["kind"] == "force") & (mesh.bc_type[colloc] == "h").all(axis=1))
        if h_rows == "mean":
            ih = ih[_near_singular_nodes(els, colloc[ih], MEAN_REACH, mesh.trapezoid_restart_points())]
        if len(ih):
            h_mean = _element_mean_points(rec, ih, els, colloc, side * off, nx, ny)
            Tg, Tl = _apply_mean_tractions(mesh, h_mean, Tg, Tl, nx, ny, sx, sy, pe, kq)
            ks, idx_f, _ = mesh.subset("force")
            Tf = mesh.transform("force", geometry=geometry)
            Tf = Tf if geometry == "antiplane" else Tf.reshape(Tf.shape[0] * 2, -1)
            cols_f = mesh.columns("force", geometry=geometry)
            for i in ih:  # the node matrix is the identity in the local frame: the element's own node values
                le = int(rec["local"][i])
                op = np.zeros((pe, n_cols))
                op[:, cols_f] = sum(_QUAD_FORCE_MEAN[j] * Tf[pe * (3 * le + j): pe * (3 * le + j + 1)]
                                    for j in range(3))
                ops[i] = op
    if t_rows != "point" and _row_type in (None, "t") and "slip" in mesh.kinds and len(colloc):
        # any traction component (a roller's t_local too; its u_local row reads U, which is unchanged)
        it_ = np.flatnonzero((rec["kind"] == "slip") & np.isin(mesh.bc_type[colloc], ("t", "t_local")).any(axis=1))
        if t_rows == "mean":
            it_ = it_[_near_singular_nodes(els, colloc[it_], MEAN_REACH,
                                           mesh.trapezoid_restart_points() if "force" in mesh.kinds else None)]
        if len(it_):
            t_mean = _element_mean_points(rec, it_, els, colloc, side * off, nx, ny)
            Tg, Tl = _apply_mean_tractions(mesh, t_mean, Tg, Tl, nx, ny, sx, sy, pe, kq)
    mu_side = np.where(side < 0, mesh.mu_minus, mesh.mu_plus)[colloc]
    # background (remote) field: its contribution to each row moves to the right-hand side
    if background is not None:
        bg = background(xo, yo)
        names_u, names_s, _ = _COMPONENTS[geometry]
        u_bg = np.stack([np.asarray(bg[n], float) for n in names_u], axis=1)  # (n_colloc, pe)
        sb = [np.asarray(bg[n], float) for n in names_s]
        if pe == 1:
            t_bg = (sb[0] * nx + sb[1] * ny)[:, None]
            tl_bg = t_bg
        else:
            tx, ty = sb[0] * nx + sb[2] * ny, sb[2] * nx + sb[1] * ny
            t_bg = np.stack((tx, ty), axis=1)
            tl_bg = np.stack((tx * sx + ty * sy, tx * nx + ty * ny), axis=1)
        for mm in (h_mean, t_mean):  # element-mean rows read the mean background traction too
            if mm is not None:
                t_bg, tl_bg = np.array(t_bg, float), np.array(tl_bg, float)
                t_bg[mm["rows"]], tl_bg[mm["rows"]] = _mean_traction(background, mm, nx, ny, names_s, pe, sx, sy)

    def flat(K, i, c):
        return K[i, :, c].ravel() if pe == 1 else K[i, :, c, :].ravel()

    A, b, rows = [], [], {"element": [], "component": [], "type": [], "x": [], "y": [], "_point": []}
    for i, e in enumerate(colloc):
        for c in range(pe):
            t = mesh.bc_type[e, c] if _row_type is None else _row_type
            if t == "s":
                row = ops[i][c]
            elif t == "u":
                row = flat(U, i, c)
            elif t == "u_local":  # (R^T U)_c: along the element (c = 0) or its normal (c = 1)
                if pe == 1:
                    row = flat(U, i, 0)
                else:
                    dx, dy = (sx[i], sy[i]) if c == 0 else (nx[i], ny[i])
                    row = dx * flat(U, i, 0) + dy * flat(U, i, 1)
            elif t == "t":
                row = mu_side[i] / mu * flat(Tg, i, c)
            elif t == "t_local":
                row = mu_side[i] / mu * flat(Tl, i, c)
            else:  # "h": force density = interface line force from the traction
                kappa = interface_kappa(mesh.mu_minus[e], mesh.mu_plus[e], side)
                if pe == 1:  # antiplane force kernel convention: mu0 lap(u) = f delta
                    row = ops[i][0] + kappa * flat(Tg, i, 0)
                else:  # plane-strain Kelvin convention: force acts along f
                    R = els.rot_mats[e]
                    t_local_c = R[0, c] * flat(Tg, i, 0) + R[1, c] * flat(Tg, i, 1)  # (R^T T)_c
                    row = ops[i][c] - kappa * t_local_c
                if gravity is not None and pe == 2 and drho[e] != 0:
                    # a density jump adds the line force (mu / mu_opp) [rho] (g u_e + phi_1) n (reference units)
                    mu_opp = mesh.mu_plus[e] if side < 0 else mesh.mu_minus[e]
                    gn = R[0, c] * nx[i] + R[1, c] * ny[i]
                    row = row - mu / mu_opp * drho[e] * gn * chi_h[i]
            if gravity is not None and _robin and t in ("t", "t_local") and robin[e] != 0:
                # true traction of the modified stress plus chi n = the physical traction (note 4.2)
                dirn = (nx[i] if c == 0 else ny[i]) if t == "t" else float(c == 1)
                row = row + robin[e] * dirn * chi_r[i]
            A.append(row)
            rhs = 0.0 if t == "h" else mesh.bc_value[e, c] if mesh.bc_value is not None else 0.0
            if background is not None:
                if t == "u":
                    rhs -= u_bg[i, c]
                elif t == "u_local":
                    if pe == 1:
                        rhs -= u_bg[i, 0]
                    else:
                        dx, dy = (sx[i], sy[i]) if c == 0 else (nx[i], ny[i])
                        rhs -= dx * u_bg[i, 0] + dy * u_bg[i, 1]
                elif t == "t":
                    rhs -= mu_side[i] / mu * t_bg[i, c]
                elif t == "t_local":
                    rhs -= mu_side[i] / mu * tl_bg[i, c]
                if gravity is not None and _robin and t in ("t", "t_local") and robin[e] != 0:
                    dirn = (nx[i] if c == 0 else ny[i]) if t == "t" else float(c == 1)
                    rhs -= robin[e] * dirn * chi_bg_r[i]
                if gravity is not None and t == "h" and pe == 2 and drho[e] != 0:
                    mu_opp = mesh.mu_plus[e] if side < 0 else mesh.mu_minus[e]
                    gn = R[0, c] * nx[i] + R[1, c] * ny[i]
                    rhs += mu / mu_opp * drho[e] * gn * chi_bg_h[i]
                if t == "h":
                    if pe == 1:
                        rhs -= kappa * t_bg[i, 0]
                    else:
                        rhs += kappa * (R[0, c] * t_bg[i, 0] + R[1, c] * t_bg[i, 1])
            b.append(rhs)
            rows["element"].append(e)
            rows["component"].append(c)
            rows["type"].append(t)
            rows["x"].append(rec["x"][i])
            rows["y"].append(rec["y"][i])
            rows["_point"].append(i)
    rows["_sample"] = {"x": xo, "y": yo, "nx": nx, "ny": ny, "sx": sx, "sy": sy, "mu_side": mu_side,
                       "side": side, "mu": mu,
                       "L": L, "owner": colloc, "h_mean": h_mean, "t_mean": t_mean}
    if gravity is not None:
        rows["_sample"].update({"robin_x": rx, "robin_y": ry, "gravity": gravity, "field_h": field_h,
                                "field_r": field_r, "selfgrav": sg, "phi_h": phi_h, "phi_r": phi_r,
                                "chi_h": chi_h})  # g u_e + phi_1 per source column at the sampled points
    if "slip" in mesh.kinds and mesh.basis["slip"] == "quadratic" and _row_type is None:
        Ac, info = mesh.continuity_operator(geometry=geometry)
        A.extend(Ac)
        b.extend(np.zeros(len(Ac)))
        rows["element"].extend(info["element"])
        rows["component"].extend([-1] * len(Ac))
        rows["type"].extend(["continuity"] * len(Ac))
        rows["x"].extend(info["x"])
        rows["y"].extend(info["y"])
        rows["_point"].extend([-1] * len(Ac))
    sample = rows.pop("_sample")
    rows = {k: np.array(v) for k, v in rows.items()}
    rows["_sample"] = sample
    return np.array(A), np.array(b), rows


class PointRowsWarning(UserWarning):
    """Point (centre) collocation of interface rows of force hats (`h_rows="point"`) or of traction rows on slip
    elements (`t_rows="point"`) next to a kink, junction, tip or crossing. There the stress of a continuous force or
    slip layer on straight elements has log terms that sum to an O(h) error at element centres (exact as element
    means), so the solution is first order, and the 'h' rows multiply the error by the stiffness contrast (a stiff
    inclusion at 100:1: hats with point rows are slightly worse than trapezoids). The default rows ("mean") are second
    order there and keep centre collocation on straight runs."""


def _resolve_h_rows(mesh, h_rows):
    """The interface row rule: None is "mean" for the quadratic force bases and "point" for the linear ones
    (trapezoids), which have only centre collocation."""
    quad = "force" in mesh.kinds and mesh.basis["force"] in _QUADRATIC_FORCE
    if h_rows is None:
        return "mean" if quad else "point"
    if not quad and "force" in mesh.kinds and h_rows != "point":
        raise ValueError(f"h_rows={h_rows!r} needs the force hats (Mesh(basis={{'force': 'hat'}})); force "
                         f"{mesh.basis['force']!r} has centre collocation only (h_rows='point' or None)")
    return h_rows


def _warn_irregular_curved_faults(mesh, stacklevel=3):
    """IrregularCurvedFaultWarning: nodes between two curved prescribed-slip elements (bc "s" on both components;
    curved: kinked at every two-element non-corner end node, so straight elements and the join of a curve with a
    straight run never count), not corners, with a kink above IRREGULAR_MIN_ANGLE and a length ratio above
    IRREGULAR_RATIO: there the chord factor cos(phi_e / 2) jumps with the lengths, not with the curvature."""
    if "slip" not in mesh.kinds or mesh.bc_type is None:
        return
    sub, idx, _ = mesh.subset("slip")
    prescribed = (mesh.bc_type[idx] == "s").all(axis=1)
    if prescribed.sum() < 2:
        return
    h = np.asarray(sub.lengths, float)
    corners = {tuple(q) for q in slip_gradient_corners(sub)}
    kinks = _kink_table(sub)
    # an element is curved when every two-element node at its ends (corners aside) is kinked: a straight element,
    # e.g. a straight run joining a curve, has chord factor 1 whatever its length
    ends = {}
    for q, (a, b, th) in kinks.items():
        if q not in corners:
            for e in (a, b):
                ends.setdefault(e, []).append(th)
    curved = {e: min(ths) > IRREGULAR_MIN_ANGLE for e, ths in ends.items()}
    bad = []
    for q, (a, b, th) in kinks.items():
        if (q in corners or not (prescribed[a] and prescribed[b]) or th <= IRREGULAR_MIN_ANGLE
                or not (curved.get(a) and curved.get(b))):
            continue
        r = max(h[a], h[b]) / min(h[a], h[b])
        if r > IRREGULAR_RATIO:
            bad.append((r, q))
    if bad:
        r, q = max(bad)
        warnings.warn(
            f"{len(bad)} node(s) of a curved prescribed-slip fault join elements of unequal length (largest ratio "
            f"{r:.2f} at ({q[0]:.4g}, {q[1]:.4g})). Plain slip values on such a mesh do not sample one smooth slip "
            "(each chord's centre lies inside the curve by its own sagitta), and the fault tractions do not converge "
            "under refinement. Grade the element lengths smoothly along the fault, or give the slip values as "
            "bemcs.chord_slip(els, values) (notes/curved_faults_theory.md C.7).",
            IrregularCurvedFaultWarning, stacklevel=stacklevel)


def _warn_point_rows(mesh, rec, colloc, h_rows, t_rows, stacklevel=3):
    """`PointRowsWarning` when point rows lie next to a singular node (`_near_singular_nodes`)."""
    if not len(colloc):
        return
    bc = mesh.bc_type[colloc]
    found = []
    if h_rows == "point" and "force" in mesh.kinds and mesh.basis["force"] in _QUADRATIC_FORCE:
        ih = np.flatnonzero((rec["kind"] == "force") & (bc == "h").all(axis=1))
        if len(ih) and _near_singular_nodes(mesh.els, colloc[ih], MEAN_REACH, mesh.trapezoid_restart_points()).any():
            found.append("h_rows (interface rows of the force hats)")
    if t_rows == "point" and "slip" in mesh.kinds:
        it_ = np.flatnonzero((rec["kind"] == "slip") & np.isin(bc, ("t", "t_local")).any(axis=1))
        extra = mesh.trapezoid_restart_points() if "force" in mesh.kinds else None
        if len(it_) and _near_singular_nodes(mesh.els, colloc[it_], MEAN_REACH, extra).any():
            found.append("t_rows (traction rows on slip elements)")
    if found:
        warnings.warn(
            f"point collocation of {' and '.join(found)} next to a kink, junction, tip or crossing: first order there, "
            "and at an interface the error is multiplied by the stiffness contrast. The default 'mean' rows are second "
            "order there and point-collocated on straight runs.", PointRowsWarning, stacklevel=stacklevel)


def _near_singular_nodes(els, owners, reach, extra=None):
    """Boolean per element in `owners`: its centre is within (reach + 1/2) element lengths of a singular node of the
    whole mesh, a node not shared by exactly two collinear elements (a kink, a junction, a chain tip, a crossing or
    an overlap). There the stress of a continuous slip or force layer has log terms whose sum is O(h) at midpoints
    and exact as an element mean; on straight runs midpoint collocation is superconvergent and consistent with
    centre-valued loads, so `assemble` keeps it there (proposed and measured by the testing session). `extra`
    ((k, 2) points) adds singular points that are no such node, e.g. a fault crossing an interface inside a fault
    element (`Mesh.trapezoid_restart_points`)."""
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (els.x1, els.y1, els.x2, els.y2))
    at = {}
    for e in range(len(x1)):
        for q in ((x1[e], y1[e]), (x2[e], y2[e])):
            at.setdefault(q, []).append(e)
    sing = []
    for q, es in at.items():
        if len(es) != 2:
            sing.append(q)
            continue
        a, b = es
        ta = np.array([x2[a] - x1[a], y2[a] - y1[a]])
        tb = np.array([x2[b] - x1[b], y2[b] - y1[b]])
        if abs(ta @ tb) < (1 - 1e-10) * np.linalg.norm(ta) * np.linalg.norm(tb):
            sing.append(q)
    owners = np.asarray(owners, int)
    if extra is not None and len(extra):
        sing += [tuple(p) for p in np.asarray(extra, float).reshape(-1, 2)]
    sing += [tuple(p) for p in _element_intersections(els)]
    if not len(sing) or not len(owners):
        return np.zeros(len(owners), bool)
    S = np.array(sing, float)
    xc, yc = 0.5 * (x1 + x2)[owners], 0.5 * (y1 + y2)[owners]
    L = np.hypot(x2 - x1, y2 - y1)[owners]
    d = np.full(len(owners), np.inf)
    for k in range(0, len(S), 512):  # chunks: n_owners x 512
        Sk = S[k: k + 512]
        d = np.minimum(d, np.hypot(Sk[:, 0][None] - xc[:, None], Sk[:, 1][None] - yc[:, None]).min(axis=1))
    return d < (reach + 0.5) * L * (1 + 1e-9)


def _element_intersections(els, chunk=256, tol=1e-9):
    """Points where two elements meet other than at a shared node: crossings inside both elements, and a node lying
    inside another element (a T without a shared node). (k, 2) array."""
    x1, y1, x2, y2 = (np.asarray(v, float) for v in (els.x1, els.y1, els.x2, els.y2))
    n = len(x1)
    dx, dy = x2 - x1, y2 - y1
    out = []
    for a in range(0, n, chunk):
        i = np.arange(a, min(a + chunk, n))[:, None]
        rx, ry = dx[i], dy[i]
        den = rx * dy[None] - ry * dx[None]  # (chunk, n)
        qx, qy = x1[None] - x1[i], y1[None] - y1[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (qx * dy[None] - qy * dx[None]) / den  # along i
            u = (qx * ry - qy * rx) / den  # along j
        ok = (np.abs(den) > 1e-14 * (np.hypot(rx, ry) * np.hypot(dx, dy)[None])) & (t > -tol) & (t < 1 + tol) \
            & (u > -tol) & (u < 1 + tol)
        # not at a shared node: the intersection must be inside at least one of the two (not both at endpoints)
        end_i = (t < tol) | (t > 1 - tol)
        end_j = (u < tol) | (u > 1 - tol)
        ok &= ~(end_i & end_j)
        ok &= np.arange(n)[None] > i  # each pair once
        ii, jj = np.nonzero(ok)
        if len(ii):
            ti = t[ii, jj]
            out.append(np.c_[x1[i[ii, 0]] + ti * dx[i[ii, 0]], y1[i[ii, 0]] + ti * dy[i[ii, 0]]])
    return np.vstack(out) if out else np.zeros((0, 2))


def _element_mean_points(rec, sel, els, colloc, offset, nx, ny):
    """The quadrature points of element-mean rows (`mean_rule`, H_MEAN_POINTS per element) for the collocation
    points `sel`, moved off the element by `offset` (per point, along n) like the centre points. Returns the dict
    stored in rows["_sample"] ("h_mean", "t_mean"): rows (indices into the collocation points), x, y (n, n_q), w."""
    q, wq = mean_rule(H_MEAN_POINTS)
    e_ = colloc[sel]
    Rq = np.asarray(els.rot_mats)[e_]
    wl = np.asarray(els.half_lengths)[e_][:, None] * q[None]
    qx = rec["x"][sel][:, None] + Rq[:, 0, 0][:, None] * wl + (offset * nx)[sel][:, None]
    qy = rec["y"][sel][:, None] + Rq[:, 1, 0][:, None] * wl + (offset * ny)[sel][:, None]
    return {"rows": sel, "x": qx, "y": qy, "w": wq}


def _apply_mean_tractions(mesh, mm, Tg, Tl, nx, ny, sx, sy, pe, kq):
    """Tg, Tl (global, local traction kernels at the collocation points) with the rows of `mm` replaced by their
    element means. kq(x, y) gives the (U, S) kernels of the mesh at points."""
    r, n_q = mm["rows"], len(mm["w"])
    Sq = kq(mm["x"].ravel(), mm["y"].ravel())[1]

    def rp(a):
        return np.repeat(a[r], n_q)

    def mean(K):
        return np.tensordot(mm["w"], K.reshape(len(r), n_q, *K.shape[1:]), axes=([0], [1]))
    Tg = np.array(Tg)
    Tg[r] = mean(traction_kernels(Sq, rp(nx), rp(ny)))
    if pe == 1:
        return Tg, Tg
    Tl = np.array(Tl)
    Tl[r] = mean(traction_kernels(Sq, rp(nx), rp(ny), rp(sx), rp(sy)))
    return Tg, Tl


def _mean_traction(field, mm, nx, ny, names_s, pe, sx=None, sy=None):
    """Mean over each element-mean row's points of the traction of a field (callable): global (n, pe), and with
    sx, sy also local (t, n)."""
    r = mm["rows"]
    f = field(mm["x"].ravel(), mm["y"].ravel())
    n_q = mm["x"].shape[1]
    sb = [(np.asarray(f[n], float) * np.ones(mm["x"].size)).reshape(len(r), n_q) @ mm["w"] for n in names_s]
    if pe == 1:
        g = (sb[0] * nx[r] + sb[1] * ny[r])[:, None]
        return (g, g) if sx is not None else g
    tx, ty = sb[0] * nx[r] + sb[2] * ny[r], sb[2] * nx[r] + sb[1] * ny[r]
    g = np.stack((tx, ty), axis=1)
    if sx is None:
        return g
    return g, np.stack((tx * sx[r] + ty * sy[r], tx * nx[r] + ty * ny[r]), axis=1)


def row_field_values(mesh, rows, field, *, geometry, row_type=None):
    """What a known field (a callable like a `background`) contributes to each row of `assemble`, in the
    row's own quantity: A x + v = b holds when the field is part of the solution (`assemble` moves -v to
    the right-hand side for a background). Continuity rows get 0. `row_type` overrides the row types as in
    `assemble(_row_type=...)`."""
    smp = rows["_sample"]
    pe = 1 if geometry == "antiplane" else 2
    pt = rows["_point"]
    ok = pt >= 0
    v = np.zeros(len(pt))
    if not ok.any():
        return v
    f = field(smp["x"], smp["y"])
    names_u, names_s, _ = _COMPONENTS[geometry]
    u = np.stack([np.asarray(f[n], float) * np.ones(len(smp["x"])) for n in names_u], axis=1)
    sb = [np.asarray(f[n], float) * np.ones(len(smp["x"])) for n in names_s]
    nx, ny, sx, sy = smp["nx"], smp["ny"], smp["sx"], smp["sy"]
    if pe == 1:
        tg = (sb[0] * nx + sb[1] * ny)[:, None]
        tl = tg
    else:
        tx, ty = sb[0] * nx + sb[2] * ny, sb[2] * nx + sb[1] * ny
        tg = np.stack((tx, ty), axis=1)
        tl = np.stack((tx * sx + ty * sy, tx * nx + ty * ny), axis=1)
    for key in ("h_mean", "t_mean"):  # element-mean rows (and the traction states at their points)
        mm = smp.get(key)
        if mm is not None and row_type in (None, "t"):
            tg, tl = np.array(tg, float), np.array(tl, float)
            tg[mm["rows"]], tl[mm["rows"]] = _mean_traction(field, mm, nx, ny, names_s, pe, sx, sy)
    ratio = smp["mu_side"] / smp["mu"]
    grav = smp.get("gravity") if pe == 2 else None
    if grav is not None:  # the gravity terms of the rows: chi / rho = g u_e + phi_1 of the field
        _, robin, _, drho = _gravity_roles(mesh)

        def u_at(px_, py_):
            f_ = field(px_, py_)
            return np.stack([np.asarray(f_["ux"], float) * np.ones(len(px_)),
                             np.asarray(f_["uy"], float) * np.ones(len(px_))], axis=1)[:, None, :]
        sg = smp.get("selfgrav")
        sig = _surface_mass(sg, u_at(sg["xm"], sg["ym"]), u_at(sg["xp"], sg["yp"])) if sg is not None else None
        chi_h = _chi_rows(smp["field_h"], u[:, None, :], smp["phi_h"], sig)[:, 0]
        chi_r = _chi_rows(smp["field_r"], u_at(smp["robin_x"], smp["robin_y"]), smp["phi_r"], sig)[:, 0]
    for r in np.flatnonzero(ok):
        i, c, e = int(pt[r]), int(rows["component"][r]), int(rows["element"][r])
        t = rows["type"][r] if row_type is None else row_type
        if t == "u":
            v[r] = u[i, c]
        elif t == "u_local":
            v[r] = u[i, 0] if pe == 1 else (sx[i] if c == 0 else nx[i]) * u[i, 0] + (sy[i] if c == 0 else ny[i]) * u[i, 1]
        elif t == "t":
            v[r] = ratio[i] * tg[i, c]
        elif t == "t_local":
            v[r] = ratio[i] * tl[i, c]
        elif t == "h":
            kappa = interface_kappa(mesh.mu_minus[e], mesh.mu_plus[e], smp["side"])
            if pe == 1:
                v[r] = kappa * tg[i, 0]
            else:
                R = mesh.els.rot_mats[e]
                v[r] = -kappa * (R[0, c] * tg[i, 0] + R[1, c] * tg[i, 1])
            if grav is not None and drho[e] != 0:  # as in `assemble`
                mu_opp = mesh.mu_plus[e] if smp["side"] < 0 else mesh.mu_minus[e]
                R = mesh.els.rot_mats[e]
                gn = R[0, c] * nx[i] + R[1, c] * ny[i]
                v[r] -= smp["mu"] / mu_opp * drho[e] * gn * chi_h[i]
        if grav is not None and t in ("t", "t_local") and robin[e] != 0 and row_type is None:
            dirn = (nx[i] if c == 0 else ny[i]) if t == "t" else float(c == 1)
            v[r] += robin[e] * dirn * chi_r[i]
    return v


class NetLoadWarning(UserWarning):
    """A closed loop of traction-only slip elements carries a net force (or, in plane strain, a
    net torque). Slip elements alone (a double layer) cannot carry it, so `solve` adds a point
    source inside the loop that does (`completion_sources`)."""


class InconsistentSystemWarning(UserWarning):
    """The least-squares fallback of `solve` left a large residual: the boundary data are not
    compatible with the system (no solution exists in the slip/force representation)."""


_NET_LOAD_WARN = 1e-4  # relative net load above which NetLoadWarning is raised
_NET_LOAD_ZERO = 1e-12  # relative net load below which no source is added


def _point_source_fields(geometry, xs, ys, a, xo, yo, mu, nu):
    """Reference-medium fields at (xo, yo) of the completion sources at (xs, ys).

    Antiplane a = [f]: a line force. Plane strain a = [fx, fy, c]: a Kelvin point force and a
    point rotation, u = c (-dy, dx) / r^2 (divergence-free, stress 2 mu c (2 dx dy, -2 dx dy,
    dy^2 - dx^2) / r^4 in (sxx, syy, sxy))."""
    xo, yo = np.asarray(xo, float), np.asarray(yo, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if geometry == "antiplane":
            f = a[0]
            return {"uz": _core.laplacian_pointforce_disp(xo, yo, xs, ys, f, mu),
                    "sxz": _core.laplacian_pointforce_sx(xo, yo, xs, ys, f),
                    "syz": _core.laplacian_pointforce_sy(xo, yo, xs, ys, f)}
        ux, uy = _core.kelvin_point_source_disp(xo, yo, xs, ys, a[0], a[1], mu, nu)
        sxx, syy, sxy = _core.kelvin_point_source_stress(xo, yo, xs, ys, a[0], a[1], mu, nu)
        dx, dy = xo - xs, yo - ys
        r2 = dx**2 + dy**2
        c = a[2]
        return {"ux": ux - c * dy / r2, "uy": uy + c * dx / r2,
                "sxx": sxx + 4 * mu * c * dx * dy / r2**2, "syy": syy - 4 * mu * c * dx * dy / r2**2,
                "sxy": sxy + 2 * mu * c * (dy**2 - dx**2) / r2**2}


def _interior_point(xv, yv):
    """A point well inside the simple polygon (xv, yv): its centroid if inside, otherwise the
    grid point inside that is farthest from the vertices (non-convex loops)."""
    xv, yv = np.asarray(xv, float), np.asarray(yv, float)
    a = 0.5 * np.sum(xv * np.roll(yv, -1) - np.roll(xv, -1) * yv)
    cr = xv * np.roll(yv, -1) - np.roll(xv, -1) * yv
    cx = np.sum((xv + np.roll(xv, -1)) * cr) / (6 * a)
    cy = np.sum((yv + np.roll(yv, -1)) * cr) / (6 * a)
    if _core.inpolygon(np.array([cx]), np.array([cy]), xv, yv)[0]:
        return float(cx), float(cy)
    gx, gy = np.meshgrid(np.linspace(xv.min(), xv.max(), 64), np.linspace(yv.min(), yv.max(), 64))
    gx, gy = gx.ravel(), gy.ravel()
    inside = _core.inpolygon(gx, gy, xv, yv)
    gx, gy = gx[inside], gy[inside]
    d = np.min(np.hypot(gx[:, None] - xv[None, :], gy[:, None] - yv[None, :]), axis=1)
    k = int(np.argmax(d))
    return float(gx[k]), float(gy[k])


def completion_sources(mesh, *, geometry, mu=1.0, nu=None, side=-1, values=None):
    """Point sources that carry the net load of closed traction-only loops.

    A closed loop of slip elements whose conditions are all tractions ("t", "t_local") is
    represented by displacement discontinuities only, a double layer, which carries no net
    force and no net torque. A cavity can carry any wall load, so its net part goes to a point
    source inside the loop: a line force (antiplane), or two point-force components and a
    point rotation (plane strain), with amplitudes set so that the source's tractions on the
    loop have the same net force (and torque) as the data. The rest of the data then has zero
    net load, and the slip elements carry it. For self-equilibrated data there is no source.

    If the loop bounds a body rather than a cavity, a net load has no equilibrium solution;
    the source then balances it at an interior point. `solve` warns (NetLoadWarning) in both
    cases, since the mesh does not say which side of the loop is material.

    values : (n_els, pe) boundary values to use instead of `mesh.bc_value`.
    Returns a list of dicts: "elements" (the loop), "x", "y" (source position), "amplitude"
    (antiplane [f]; plane strain [fx, fy, c]), "net" (net force, and torque about the source),
    "relative" (net load relative to the total load on the loop).
    """
    vals = mesh.bc_value if values is None else np.asarray(values, float).reshape(mesh.n_els, -1)
    if mesh.bc_type is None or vals is None:
        return []
    pe = 1 if geometry == "antiplane" else 2
    els = mesh.els
    is_t = (np.asarray(mesh.labels) == "s") & np.isin(mesh.bc_type, ("t", "t_local")).all(axis=1)
    idx = np.flatnonzero(is_t)
    if len(idx) < 3:
        return []
    mu_side = np.where(side < 0, mesh.mu_minus, mesh.mu_plus) / mu if mesh.mu_minus is not None \
        else np.ones(mesh.n_els)
    out = []
    for chain, closed in _chains(_subset_els(els, idx)):
        if not closed:
            continue
        loop = idx[chain]
        xc, yc = np.asarray(els.x_centers)[loop], np.asarray(els.y_centers)[loop]
        nx, ny = np.asarray(els.x_normals)[loop], np.asarray(els.y_normals)[loop]
        L = np.hypot(np.asarray(els.x2)[loop] - np.asarray(els.x1)[loop],
                     np.asarray(els.y2)[loop] - np.asarray(els.y1)[loop])
        v = vals[loop, :pe]
        if pe == 1:
            t = v
        else:  # global traction vectors; "t_local" components are (along the element, normal)
            loc = mesh.bc_type[loop, 0] == "t_local"
            sx, sy = np.asarray(els.x_shears)[loop], np.asarray(els.y_shears)[loop]  # as the rows
            t = np.where(loc[:, None], np.column_stack([v[:, 0] * sx + v[:, 1] * nx, v[:, 0] * sy + v[:, 1] * ny]), v)
        x0, y0 = _interior_point(xc, yc)

        def net_of(tt):  # net force (and torque about the source point), midpoint rule at the centres
            f = (tt * L[:, None]).sum(axis=0)
            if pe == 1:
                return f
            torque = np.sum(((xc - x0) * tt[:, 1] - (yc - y0) * tt[:, 0]) * L)
            return np.r_[f, torque]

        net = net_of(t)
        scale = np.sum(np.abs(t) * L[:, None])
        if pe == 2:
            r_max = np.max(np.hypot(xc - x0, yc - y0))
            rel = max(np.hypot(net[0], net[1]) / scale, abs(net[2]) / (scale * r_max)) if scale > 0 else 0.0
        else:
            rel = abs(net[0]) / scale if scale > 0 else 0.0
        if rel <= _NET_LOAD_ZERO:
            continue
        # net true traction of a unit source of each kind, sampled like the traction rows
        G = np.zeros((len(net), len(net)))
        for j in range(len(net)):
            a = np.eye(len(net))[j]
            f = _point_source_fields(geometry, x0, y0, a, xc, yc, mu, nu)
            if pe == 1:
                tt = (f["sxz"] * nx + f["syz"] * ny)[:, None]
            else:
                tt = np.column_stack([f["sxx"] * nx + f["sxy"] * ny, f["sxy"] * nx + f["syy"] * ny])
            G[:, j] = net_of(mu_side[loop][:, None] * tt)
        out.append({"elements": loop, "x": x0, "y": y0, "amplitude": np.linalg.solve(G, net),
                    "net": net, "relative": rel})
    return out


def _with_sources(background, sources, geometry, mu, nu):
    """The background field plus the fields of completion sources (reference medium)."""
    if not sources:
        return background

    def field(xo, yo):
        out = dict(background(xo, yo)) if background is not None else {}
        for s in sources:
            f = _point_source_fields(geometry, s["x"], s["y"], s["amplitude"], xo, yo, mu, nu)
            for k, v in f.items():
                out[k] = out.get(k, 0.0) + v
        return out

    field.mu = getattr(background, "mu", None)
    return field


def _warn_net_load(sources, geometry, stacklevel):
    for s in sources:
        if s["relative"] <= _NET_LOAD_WARN:
            continue
        what = "net force" if geometry == "antiplane" else "net force and torque"
        warnings.warn(
            f"the closed loop of traction elements {s['elements'].min()}..{s['elements'].max()} "
            f"({len(s['elements'])} elements) carries a {what} ({np.round(s['net'], 6).tolist()}, "
            f"{s['relative']:.1e} of its total load). Slip elements alone cannot carry it, so a point "
            f"source at ({s['x']:.4g}, {s['y']:.4g}) inside the loop carries it "
            f"(`bemcs.completion_sources`). For a cavity this is the correct far field. If the loop "
            f"bounds a body, the load is not in equilibrium and the source balances it: make the "
            f"tractions self-equilibrated.",
            NetLoadWarning, stacklevel=stacklevel + 1)


def gauge_border(mesh, *, geometry, rows, side=-1, nu=None, gravity=None):
    """Gauge rows and load columns for the rigid-body null modes of the free bodies of a mesh
    (`Mesh.domain`), or None when there are none.

    Each null mode of a free body is a rigid jump across the elements separating it from the rest
    (`Body.boundary`). The gauge row sets its amplitude to zero: the length-weighted mean, over
    those elements, of the slip at the element centres projected on the rigid motion. The load
    column adds a uniform rigid-mode load to the boundary rows of those elements: its multiplier
    absorbs the part of the data with no equilibrium solution (a net force or torque on the body),
    so the bordered system [[A, C], [G, 0]] is square and regular.

    With flat gravity, a rigid motion that moves a density boundary of the body vertically (a Robin
    traction row or a density interface on its boundary) is resisted by buoyancy and is no null mode:
    only the modes with no vertical displacement on those elements are gauged (the horizontal
    translation, for a body with a density contrast all round). Radial gravity without self-gravity
    resists the radial motion the same way (both translations; the rotation about the centre stays
    null); with self-gravity a translation carries its own potential and every rigid mode is gauged.

    A free region whose boundary rows are all displacement rows is the far side of those rows (the
    inside of a rigid core whose outside is held): its "rigid motion" is fictitious, and the load that
    the held boundary transmits must reach it. Its load column is then a point source at a point inside
    it (antiplane: a line force; plane strain: two force components and a point rotation), whose
    amplitude, the reaction, is an unknown that `solve` appends to x (`reaction_sources`).

    Returns (G (k, n_cols), C (n_rows, k), info, sources): info a list of (body index, mode index) per
    row; sources per column None (uniform load) or a dict x, y, amplitude (unit source of that column)."""
    dom = mesh.domain(geometry=geometry, side=side)
    free = [b for b in dom.bodies if b.n_modes]
    if not free:
        return None
    gravity = _check_gravity(gravity, geometry, mesh) if geometry == "planestrain" else None
    from .domain import _rigid_modes
    els = mesh.els
    pe = 1 if geometry == "antiplane" else 2
    n_cols = mesh.n_columns(geometry=geometry)
    if "slip" not in mesh.kinds:
        return None
    cols = mesh.columns("slip", geometry=geometry)
    sub, idx, _ = mesh.subset("slip")
    g2l = np.full(mesh.n_els, -1)
    g2l[idx] = np.arange(len(idx))
    T = mesh.transform("slip", geometry=geometry)
    L = np.asarray(els.lengths)
    typ, rel, comp = rows["type"], rows["element"], rows["component"]
    G, C, info, sources = [], [], [], []
    mu_ref = rows["_sample"]["mu"]
    for b in free:
        el, sd = b.boundary, b.boundary_sides
        if not len(el) or (g2l[el] < 0).any():
            continue
        sign = -sd  # +1 where the body is on the -n side (the element normal points out of the body)
        cx, cy = b.centre
        rm = _rigid_modes(geometry, els.x_centers[el], els.y_centers[el], cx, cy, b.scale)  # (e, r, dim)
        on = {int(e): float(s) for e, s in zip(el, sign)}
        r_idx = np.flatnonzero(np.isin(rel, el) & np.isin(typ, ("t", "t_local", "u", "u_local")))
        rmr = _rigid_modes(geometry, rows["x"][r_idx], rows["y"][r_idx], cx, cy, b.scale)
        modes_b = b.modes
        if gravity is not None and pe == 2 and not (gravity["kind"] == "radial" and gravity["self_gravity"]):
            _, robin, _, drho = _gravity_roles(mesh)
            buoyant = el[(robin[el] != 0) | (drho[el] != 0)]
            if len(buoyant):
                rmb = _rigid_modes(geometry, els.x_centers[buoyant], els.y_centers[buoyant], cx, cy, b.scale)
                _, ex, ey = _gravity_field(gravity, els.x_centers[buoyant], els.y_centers[buoyant])
                du = np.einsum("kr,erd->ekd", modes_b, rmb)
                cons = ex[:, None] * du[:, :, 0] + ey[:, None] * du[:, :, 1]  # vertical (radial) displacement per mode
                _, sv, vt = np.linalg.svd(cons, full_matrices=True)
                rank = int(np.sum(sv > 1e-9 * max(sv.max(), 1.0)))
                modes_b = vt[rank:] @ modes_b
        held = len(r_idx) and np.isin(typ[r_idx], ("u", "u_local")).all()
        if held:
            reg = max(b.regions, key=lambda r: dom.regions[r].area)
            px, py = dom.regions[reg].point
        for k, mode in enumerate(modes_b):
            g = np.zeros(n_cols)
            d = np.einsum("r,erd->ed", mode, rm)  # rigid displacement at the element centres
            for j, e in enumerate(el):
                s = 3 * g2l[e] + 1  # centre node of the element-basis slip
                w = L[e] * sign[j]
                if pe == 1:
                    g[cols] += w * d[j, 0] * T[s]
                else:
                    u = (np.array([els.x_shears[e], els.y_shears[e]]), np.array([els.x_normals[e], els.y_normals[e]]))
                    g[cols] += w * sum((d[j] @ u[l]) * T[s, l] for l in range(2)).ravel()
            c = np.zeros(len(typ))
            dr = np.einsum("r,erd->ed", mode, rmr)
            for jj, i in enumerate(r_idx):
                e = int(rel[i])
                if pe == 1:
                    direction = np.array([1.0])
                elif typ[i].endswith("_local"):
                    direction = (np.array([els.x_shears[e], els.y_shears[e]]) if comp[i] == 0
                                 else np.array([els.x_normals[e], els.y_normals[e]]))
                else:
                    direction = np.eye(2)[comp[i]]
                c[i] = on[e] * (dr[jj] @ direction)
            src = None
            if held:  # the reaction: a point source inside the region, of the mode's kind
                amp = np.array([1.0]) if pe == 1 else np.asarray(mode, float) * np.r_[1.0, 1.0, b.scale]
                src = {"x": px, "y": py, "amplitude": amp}
                c = row_field_values(mesh, rows, _source_field(geometry, px, py, amp, mu_ref, nu), geometry=geometry)
            if np.abs(g).max() > 0 and np.abs(c).max() > 0:
                G.append(g / np.abs(g).max())
                C.append(c if held else c / np.abs(c).max())
                info.append((b.index, k))
                sources.append(src)
    if not G:
        return None
    mesh._cache[("reactions", geometry)] = [s for s in sources if s is not None]
    return np.array(G), np.array(C).T, info, sources


def _source_field(geometry, x0, y0, amp, mu, nu):
    return lambda xo, yo: _point_source_fields(geometry, x0, y0, amp, xo, yo, mu, nu)


def reaction_sources(mesh, *, geometry):
    """The reaction point sources of the last `solve` / operator built on this mesh (`gauge_border`): a
    list of dicts x, y, amplitude (per unit entry of the appended part of x)."""
    return mesh._cache.get(("reactions", geometry), [])


def _bordered_full(A, E, Rr):
    """[[A, E], [Rr]] with the extra columns E (n, k) and rows Rr (k, n + k) scaled like the rows of A.
    Returns (matrix, cf, rf): unknown j of the extra block is cf[j] times the solved value; the right-hand
    side of extra row i is multiplied by rf[i]."""
    n = A.shape[1]
    s = float(np.median(np.abs(A).max(axis=1))) or 1.0
    cf = s / np.maximum(np.abs(E).max(axis=0), 1e-300)
    rf = s / np.maximum(np.abs(Rr[:, :n]).max(axis=1), 1e-300)
    top = np.hstack([A, E * cf])
    bottom = np.hstack([Rr[:, :n] * rf[:, None], Rr[:, n:] * cf[None, :] * rf[:, None]])
    return np.vstack([top, bottom]), cf, rf


def _border_system(mesh, A, rows, border, drv, CT, geometry, nu):
    """Extra columns and rows of the gauge and driven borders, in the order: reaction sources, uniform
    loads, driven rigid motions. Returns (E, Rr, layout) with layout the column counts and the index map
    of the gauge rows."""
    n = A.shape[1]
    cols, mono_cols, uni_cols = [], [], []
    gauge_rows = []
    if border is not None:
        G, C, info, srcs = border
        mono = [j for j, s in enumerate(srcs) if s is not None]
        uni = [j for j, s in enumerate(srcs) if s is None]
        mono_cols, uni_cols = C[:, mono], C[:, uni]
        gauge_rows = list(G)
    n_m, n_u = mono_cols.shape[1] if len(mono_cols) else 0, uni_cols.shape[1] if len(uni_cols) else 0
    n_d = 0 if drv is None else drv.D.shape[1]
    E = np.zeros((A.shape[0], n_m + n_u + n_d))
    if n_m:
        E[:, :n_m] = mono_cols
    if n_u:
        E[:, n_m:n_m + n_u] = uni_cols
    if n_d:
        E[:, n_m + n_u:] = drv.D
    k = E.shape[1]
    R = np.zeros((len(gauge_rows) + n_d, n + k))
    for i, g in enumerate(gauge_rows):
        R[i, :n] = g
    if n_d:
        R[len(gauge_rows):, :n] = drv.W @ CT
        if n_m:  # the reaction sources' tractions on the driven elements
            for j, s in enumerate([s for s in border[3] if s is not None]):
                f = _source_field(geometry, s["x"], s["y"], s["amplitude"], rows["_sample"]["mu"], nu)
                R[len(gauge_rows):, n + j] = drv.W @ row_field_values(mesh, rows, f, geometry=geometry, row_type="t")
    return E, R, (n_m, n_u, n_d, len(gauge_rows))


@dataclass
class DrivenBorder:
    """Resultant rows of driven bodies (`driven_border`).

    D (n_rows, k): the rigid-motion columns (A x + D a = b on the displacement rows of the driven elements);
    W (k, n_rows): weights mapping true-traction rows to resultants (Q = W @ CT is the resultant operator);
    values (k,): the prescribed resultants; info: (group, mode name) per row; centre, scale per group (the
    rotation unknown is scale * angle)."""

    D: np.ndarray
    W: np.ndarray
    values: np.ndarray
    info: list
    centre: list
    scale: list


def driven_border(mesh, driven, *, geometry, rows, side=-1):
    """Resultant rows for bodies driven by a prescribed force or torque (notes/viscoelastic_theory.md 5.7).

    `driven` is a list of dicts, one per driven body:

    - "elements": the elements through which the body is driven (for example the boundary of a rigid core,
      or the far end of a plate). Each needs displacement conditions ("u" / "u_local"), sampled on an
      elastic side; their displacement becomes the given values plus an unknown rigid motion of the body.
    - "force": the net load applied to the material through those elements, F = integral of sigma.n ds
      with each element's own normal n (pointing out of the material when side=-1): antiplane a scalar
      (along z), plane strain (Fx, Fy). None holds the translations instead (no unknown, no row).
    - "torque" (plane strain): the net moment about "centre" of those tractions; None holds the rotation.
    - "centre" (plane strain, optional): default the length-weighted mean of the element centres.

    Each driven mode adds an unknown (a translation, or a rotation) and a row (its resultant equals the
    given value). The integral is a midpoint sum over the elements with displacement rows, scaled to the
    whole length of the group (tip elements of a hat basis have no row). Returns a `DrivenBorder`."""
    if not driven:
        return None
    if isinstance(driven, dict):
        driven = [driven]
    els = mesh.els
    pe = 1 if geometry == "antiplane" else 2
    typ, rel, comp = rows["type"], rows["element"], rows["component"]
    L = np.asarray(els.lengths)
    used = set()
    D, W, values, info, centres, scales = [], [], [], [], [], []
    for g, spec in enumerate(driven):
        unknown = set(spec) - {"elements", "force", "torque", "centre"}
        if unknown:
            raise ValueError(f"driven[{g}]: unknown key(s) {sorted(unknown)} (elements, force, torque, centre)")
        el = np.unique(np.asarray(spec.get("elements", []), int))
        if not len(el) or el.min() < 0 or el.max() >= mesh.n_els:
            raise ValueError(f"driven[{g}]: elements must be mesh rows 0..{mesh.n_els - 1}")
        if used & set(el.tolist()):
            raise ValueError(f"driven[{g}]: element(s) {sorted(used & set(el.tolist()))} are in another group")
        used |= set(el.tolist())
        no_u = [int(e) for e in el if not np.isin(mesh.bc_type[e], ("u", "u_local")).any()]
        if no_u:
            raise ValueError(f"driven[{g}]: element(s) {no_u[:10]} have no displacement condition ('u' / "
                             "'u_local'); a driven body moves its elements rigidly, so they need one")
        force, torque = spec.get("force"), spec.get("torque")
        if geometry == "antiplane":
            if torque is not None:
                raise ValueError(f"driven[{g}]: antiplane has no torque (the rigid motion is a translation along z)")
            if force is None:
                raise ValueError(f"driven[{g}]: give the force (antiplane: a scalar along z)")
            force = np.atleast_1d(np.asarray(force, float))
            if force.shape != (1,):
                raise ValueError(f"driven[{g}]: antiplane force is a scalar")
        else:
            if force is None and torque is None:
                raise ValueError(f"driven[{g}]: give a force (Fx, Fy), a torque, or both")
            if force is not None:
                force = np.asarray(force, float)
                if force.shape != (2,):
                    raise ValueError(f"driven[{g}]: plane-strain force is (Fx, Fy)")
        r_idx = np.flatnonzero(np.isin(rel, el) & np.isin(typ, ("u", "u_local")))
        if not len(r_idx):
            raise ValueError(f"driven[{g}]: none of its elements has a collocation row (tips only?)")
        rowed = np.unique(rel[r_idx])
        cx, cy = spec.get("centre") or (float(np.sum(L[el] * els.x_centers[el]) / L[el].sum()),
                                        float(np.sum(L[el] * els.y_centers[el]) / L[el].sum()))
        dist = np.hypot(np.asarray(els.x_centers)[el] - cx, np.asarray(els.y_centers)[el] - cy)
        scale = float(np.sqrt(np.mean(dist**2))) if np.any(dist > 0) else 1.0
        centres.append((cx, cy))
        scales.append(scale)
        from .domain import _rigid_modes
        modes = [(0, "force")] if pe == 1 else []
        if pe == 2 and force is not None:
            modes += [(0, "force_x"), (1, "force_y")]
        if pe == 2 and torque is not None:
            modes.append((2, "torque"))
        stretch = L[el].sum() / L[rowed].sum()
        rm = _rigid_modes(geometry, rows["x"][r_idx], rows["y"][r_idx], cx, cy, scale)  # (rows, r, dim)
        for k, name in modes:
            d_col = np.zeros(len(typ))
            w_row = np.zeros(len(typ))
            for jj, i in enumerate(r_idx):
                e = int(rel[i])
                if pe == 1:
                    direction = np.array([1.0])
                elif typ[i] == "u_local":
                    direction = (np.array([els.x_shears[e], els.y_shears[e]]) if comp[i] == 0
                                 else np.array([els.x_normals[e], els.y_normals[e]]))
                else:
                    direction = np.eye(2)[comp[i]]
                d_col[i] = -(rm[jj, k] @ direction)
                # true-traction rows (global components) at the same collocation point carry the resultant
                w_row[i] = L[e] * stretch * rm[jj, k][comp[i]] if pe == 2 else L[e] * stretch
            D.append(d_col)
            W.append(w_row)
            if name == "torque":
                values.append(float(torque) / scale)
            else:
                values.append(float(force[k]))
            info.append((g, name))
        # a "u_local" row carries a local component; the traction rows are global, so every displacement
        # row of a driven element must be global in plane strain (or both components local and rotated)
        if pe == 2 and (typ[r_idx] == "u_local").any():
            raise ValueError(f"driven[{g}]: use global 'u' conditions on driven elements in plane strain")
        if pe == 2 and not all((np.isin(mesh.bc_type[e], ("u",))).all() for e in el):
            raise ValueError(f"driven[{g}]: both components of a driven element must be displacements ('u') "
                             "in plane strain")
    return DrivenBorder(np.array(D).T, np.array(W), np.array(values), info, centres, scales)


def _bordered_blocks(A, cols, rows_):
    """[[A, C1, C2, ...], [R1, 0], [R2, 0], ...] with every block scaled like the rows of A. Returns the
    matrix, the column scale factors and the row scale factors (divide a column's multiplier by its factor
    to get it in the units of the unscaled column; multiply a row's right-hand side by its factor)."""
    s = float(np.median(np.abs(A).max(axis=1))) or 1.0
    C = np.hstack(cols) if cols else np.zeros((A.shape[0], 0))
    R = np.vstack(rows_) if rows_ else np.zeros((0, A.shape[1]))
    cf = s / np.maximum(np.abs(C).max(axis=0), 1e-300)
    rf = s / np.maximum(np.abs(R).max(axis=1), 1e-300)
    k = C.shape[1]
    return np.block([[A, C * cf], [R * rf[:, None], np.zeros((k, k))]]), cf, rf


def _bordered(A, border):
    """[[A, C], [G, 0]] with G and C scaled like the rows of A."""
    G, C = border[0], border[1]
    s = float(np.median(np.abs(A).max(axis=1))) or 1.0
    k = G.shape[0]
    return np.block([[A, s * C], [s * G, np.zeros((k, k))]]), s


def _linear_solve(A, b, solver, stacklevel=None, b_scale=None):
    """x for A x = b. "auto": LU with a condition-number estimate for square systems,
    least squares (minimum norm) when A is not square or is singular to working
    precision (reciprocal condition < 1e-12, e.g. a rigid-body null space). With
    `stacklevel`, warns when the least-squares residual, relative to the larger of |b| and
    `b_scale` (the size of the boundary data), exceeds 5e-2 (InconsistentSystemWarning). Closed
    traction loops completed by `completion_sources` leave a discretisation-level residual
    (about 1e-2 on a 64-element circle, falling with refinement): the sources are balanced
    with element-length weights, which differ by a few percent from the discrete left null
    vectors of the system."""
    import scipy.linalg as sla

    if solver not in ("auto", "lu", "lstsq"):
        raise ValueError(f"solver must be 'auto', 'lu' or 'lstsq', got {solver!r}")
    square = A.shape[0] == A.shape[1]
    if solver == "lu" and not square:
        raise ValueError(f"solver='lu' needs a square system, got {A.shape}")
    if square and solver in ("auto", "lu"):
        lu, piv = sla.lu_factor(A, check_finite=False)
        anorm = np.abs(A).sum(axis=0).max()  # 1-norm
        rcond, _ = sla.lapack.dgecon(lu, anorm, norm="1")
        if solver == "lu" or rcond > 1e-12:
            return sla.lu_solve((lu, piv), b, check_finite=False)
    x = np.linalg.lstsq(A, b, rcond=None)[0]
    if stacklevel is not None:
        nb = max(np.linalg.norm(b), b_scale or 0.0)
        res = np.linalg.norm(A @ x - b) / nb if nb > 0 else 0.0
        if res > 5e-2:
            warnings.warn(
                f"the system is singular (traction conditions only?) and its least-squares solution leaves "
                f"a relative residual of {res:.1e}: the boundary data are not compatible with the slip/force "
                f"representation, and the result does not satisfy them.",
                InconsistentSystemWarning, stacklevel=stacklevel + 1)
    return x


def _check_driven_sides(mesh, drv, driven, side):
    """Driven elements must sample an elastic side: on a viscous side the traction is not the elastic one."""
    if mesh.rheology is None:
        return
    k = "minus" if side < 0 else "plus"
    for g, spec in enumerate(driven if isinstance(driven, list) else [driven]):
        el = np.asarray(spec["elements"], int)
        if np.isfinite(mesh.rheology["eta_" + k][el]).any():
            raise NotImplementedError(
                f"driven[{g}]: its elements sample a viscous side (side={side}); the resultant of a viscous "
                "traction needs those points as states, which is not implemented. Drive the body through an "
                "elastic part (e.g. an elastic shell around the viscous region).")


def _rigid_report(drv, a, geometry):
    """Rigid motions of the driven bodies from their multipliers."""
    out = [{"translation": None, "rotation": None} for _ in drv.centre]
    for (g, name), v in zip(drv.info, a):
        if name == "force":
            out[g]["translation"] = float(v)
        elif name in ("force_x", "force_y"):
            t = list(out[g]["translation"] or (0.0, 0.0))
            t[0 if name == "force_x" else 1] = float(v)
            out[g]["translation"] = tuple(t)
        else:
            out[g]["rotation"] = float(v) / drv.scale[g]
    return out


def _warn_unbalanced(load, b, b_scale, info, stacklevel):
    """Warn when the load columns of the gauge border absorb more than 5e-2 of the data."""
    nb = max(np.linalg.norm(b), b_scale or 0.0)
    rel = np.linalg.norm(load) / nb if nb > 0 else 0.0
    if rel > 5e-2:
        bodies = sorted({i for i, _ in info})
        warnings.warn(
            f"the data on the free body(ies) {bodies} (`mesh.domain`) are not in equilibrium: {rel:.1e} of the "
            "boundary data has no solution (a net force or torque on a body whose boundary carries tractions "
            "only) and was dropped as a uniform rigid-mode load. Make the loads self-equilibrated.",
            InconsistentSystemWarning, stacklevel=stacklevel + 1)


def solve(mesh, *, geometry, mu=None, nu=None, side=-1, dr=1e-9, use_numba=None, return_system=False,
          return_info=False, proximity_tol=0.1, solver="auto", background=None, driven=None,
          return_driven=False, gravity=None, h_rows=None, t_rows="mean"):
    """Solve a BEM problem defined by a Mesh with boundary conditions.

    Force basis: quadratic hats ("hat", the default): one per force element, a C1
    piecewise-quadratic force density along each chain with free ends wherever a chain ends
    (a free surface, a wall, a junction) and cut at fault crossings (`Mesh.fault_crossings`),
    where the density jumps (`force_hats`). The interface rows are element means
    (`h_rows`). The older trapezoids ("trapezoid") are still accepted.

    The formulation follows the mesh bases:

    - slip "quadratic": the general form, element coefficients (3 per element and
      direction) with continuity rows (open nodes clamped) and one BC row per
      direction on every non-tip element;
    - slip "hat": the reduced form, one-ring hats (or the given connectivity), one
      BC row per direction at the centre of each hat element;
    - force "hat": one row per direction and force element, the mean over the element
      of the interface condition; force "trapezoid": at the centre of each trapezoid's
      middle element.

    Rows are exact: slip ("s") and force density ("h") at a collocation centre come
    from the basis transforms. "u", "u_local", "t", "t_local" and "h" rows sample the
    kernels at the collocation point itself where the sampled quantity is continuous, and
    just off the element on side `side` (default the -n side, at dr element lengths) only
    where it jumps (`_needs_side`): displacement jumps across slip elements (force
    elements leave it continuous); traction jumps across force elements, and across a slip
    element at an angle to the row's element (on its own plane a slip element's traction
    is continuous). So e.g. a free surface ("t" on slip elements) is sampled on the surface
    and a displacement condition on a slip element on its -n side. Tractions are true
    tractions, (mu_side / mu) S.n, using the modulus on that side; "h" rows impose the
    exact sharp-interface condition (`interface_kappa`).

    Parameters
    ----------
    mesh : Mesh
        With bc_type, bc_value, mu_minus and mu_plus.
    geometry : {"antiplane", "planestrain"}
    mu : float, optional
        Reference shear modulus of the kernels; leave it out. The moduli are mesh data
        (mu_minus, mu_plus on every element) and the solution does not depend on mu: the
        default is 1, or the reference modulus of `background`. Pass the same mu to
        `evaluate_fields` if you pass one here.
    nu : float
        Uniform Poisson's ratio (plane strain).
    proximity_tol : float or None
        Warn (`CollocationProximityWarning`) when a collocation point that samples the
        kernels lies within proximity_tol element lengths of another element that is
        not a neighbour (e.g. one crack crossing another next to its element centre).
        The condition there is ambiguous or poorly resolved; see
        `close_collocation_points`. None disables the check. `solve` also warns
        (`TrapezoidCrossingWarning`) when a force trapezoid spans a node where a fault
        crosses the force chain; both warnings point to a fix in the mesh or
        connectivity, which remain the user's choice.
    h_rows : {None, "mean", "all", "point"}
        Interface ("h") rows. None (default): "mean" for force hats, "point" for trapezoids. Force hats: the mean
        over their element within MEAN_REACH (2) element lengths of a kink, junction, tip or crossing and at the
        centre elsewhere ("mean"; second order on curved, polygonal interfaces and at junctions), every row a mean
        ("all"), or every row at the centre ("point"; first order at kinks and junctions, `PointRowsWarning`).
        Trapezoids: centre collocation only ("mean" or "all" raise). See `assemble`.
    t_rows : {"mean", "all", "point"}
        Traction rows ("t", "t_local") on slip elements: the same choice (default "mean"), for any force basis;
        pure centre collocation with trapezoids is h_rows=None (or "point") with t_rows="point".
    background : callable, optional
        A known reference-medium field (e.g. `uniform_background` for a remote
        stress). The total field is background + BEM: boundary conditions ("u", "u_local", "t",
        "t_local") and interface conditions ("h") apply to the total field. Pass the
        same background to `evaluate_fields` to get total fields.
    solver : {"auto", "lu", "lstsq"}
        "auto" (default): LU factorisation for square systems, with a condition
        estimate. Free bodies (bounded parts of the domain whose boundary carries
        tractions only, `mesh.domain`) have rigid-body null modes: they are found from
        the topology and the system is bordered with one gauge row (zero rigid motion)
        and one load column per mode (`gauge_border`), so it stays regular; data with
        no equilibrium on such a body warn (InconsistentSystemWarning). Any other
        singular system falls back to least squares (the minimum-norm solution) when
        its reciprocal condition is below 1e-12. "lstsq" always uses least squares
        (slower: SVD; no gauge rows); "lu" never falls back.

    Returns
    -------
    x : ndarray
        Coefficients in the kernel order: slip then force; within each, source
        coefficient (element/patch, then basis node) then direction (t, n in plane
        strain). Fields: `evaluate_fields(mesh, x, ...)`; slip/force along the
        elements: `mesh.values_on_elements(x, kind, geometry=...)`.
    driven : list of dicts, optional
        Bodies driven by a prescribed force or torque (`driven_border`): their displacement-condition
        elements move by an unknown rigid motion, and one row per driven mode fixes its resultant.
    gravity : dict, optional (plane strain)
        Flat gravity {"g": g}, acceleration g along -y, with the densities of the mesh
        (`Mesh(density=...)`; notes/viscoelastic_theory.md section 4). The unknowns describe the modified
        stress sigma' = tau - rho g u_y I, which obeys the ordinary equations; the rows apply the
        physical traction: on a traction boundary between different densities (a free surface,
        an ocean floor) the condition becomes tau.n = sigma'.n + (rho_material - rho_other) g u_y n
        (u on the denser side); a density interface ("h") carries the line force g [rho] u_y n. A
        slip element inside uniform density carries no term: its faces meet material from a depth
        that differs by the slip, whose prestress difference rho g s_y cancels the jump of
        rho g u_y, so sigma' is continuous (note 4.2). Circular gravity {"center": ..., "g": ...,
        "self_gravity": ...} uses the radial displacement and g(r) (`_check_gravity`). Prescribed
        tractions are physical tractions. Pass the same gravity to `evaluate_fields`, which returns
        physical stresses.
    (A, b, rows) : if return_system=True, also the linear system.
    layout : if return_info=True, also the `CoefficientLayout` (what each entry of x
        means; `layout.split(x)` gives the slip and force blocks).
    rigid : if return_driven=True, also the rigid motion of each driven body: a list of dicts with
        "translation" (antiplane: uz; plane strain: (ux, uy), None if held) and "rotation" (plane strain,
        radians about its centre, None if held).

    The system is solved by LU when it is square and well posed (with gauge rows for
    free bodies, see `solver`), otherwise by least squares. `return_system` returns the
    system without the gauge border.
    """
    mu_ref = _reference_mu(mu, background)
    _check_material(geometry, mu_ref, nu)
    gravity = _check_gravity(gravity, geometry, mesh)
    if gravity is not None:
        _warn_gravity_geometry(mesh, gravity, stacklevel=2)
        _warn_inverted_density(mesh, gravity, stacklevel=2)
    # closed traction-only loops with a net load: point sources inside carry it (completion_sources)
    sources = completion_sources(mesh, geometry=geometry, mu=mu_ref, nu=nu, side=side) \
        if mesh.mu_minus is not None else []
    _warn_net_load(sources, geometry, stacklevel=2)
    A, b, rows = assemble(mesh, geometry=geometry, mu=mu, nu=nu, side=side, dr=dr, use_numba=use_numba,
                          proximity_tol=proximity_tol,
                          background=_with_sources(background, sources, geometry, mu_ref, nu),
                          _stacklevel=4, gravity=gravity, h_rows=h_rows, t_rows=t_rows)
    bad = ~np.isfinite(A).all(axis=1)
    if bad.any():
        raise FloatingPointError(
            "kernels are not finite at the collocation point(s) of element(s) "
            f"{sorted(set(rows['element'][bad].tolist()))}: an element end point (node) of another "
            "fault lies on a collocation point. Use an offset dr > 0 (default 1e-9 element lengths) "
            "or move the node."
        )
    data = rows["type"] != "continuity"
    if mesh.bc_value is not None and data.any():
        b_scale = float(np.linalg.norm(mesh.bc_value[rows["element"][data], rows["component"][data]]))
    else:
        b_scale = None
    border = gauge_border(mesh, geometry=geometry, rows=rows, side=side, nu=nu, gravity=gravity) \
        if solver != "lstsq" and A.shape[0] == A.shape[1] else None
    drv = driven_border(mesh, driven, geometry=geometry, rows=rows, side=side) if driven else None
    if drv is not None and (solver == "lstsq" or A.shape[0] != A.shape[1]):
        raise ValueError("driven bodies need a square system and solver 'auto' or 'lu'")
    rigid = None
    if border is None and drv is None:
        x = _linear_solve(A, b, solver, stacklevel=2, b_scale=b_scale)
    else:
        # free bodies: gauge rows fix their rigid motion, load columns absorb data with no equilibrium;
        # driven bodies: rigid-motion columns and resultant rows
        CT, tail = None, []
        if border is not None:
            tail.append(np.zeros(len(border[2])))
        if drv is not None:
            _check_driven_sides(mesh, drv, driven, side)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                CT, bt, _ = assemble(mesh, geometry=geometry, mu=mu, nu=nu, side=side, dr=dr, use_numba=use_numba,
                                     background=_with_sources(background, sources, geometry, mu_ref, nu),
                                     _row_type="t", proximity_tol=None, gravity=gravity)
            tail.append(drv.values + drv.W @ bt)
        E, R, (n_m, n_u, n_d, _) = _border_system(mesh, A, rows, border, drv, CT, geometry, nu)
        Ab, cf, rf = _bordered_full(A, E, R)
        xb = _linear_solve(Ab, np.r_[b, rf * np.concatenate(tail)], solver, stacklevel=2, b_scale=b_scale)
        n = A.shape[1]
        mult = xb[n:] * cf
        x = np.r_[xb[:n], mult[:n_m]]  # reaction amplitudes appended (`reaction_sources`)
        if n_u:
            _warn_unbalanced(E[:, n_m:n_m + n_u] @ mult[n_m:n_m + n_u], b, b_scale, border[2], stacklevel=2)
        if drv is not None:
            rigid = _rigid_report(drv, mult[n_m + n_u:], geometry)
    out = (x,)
    if return_system:
        out += ((A, b, rows),)
    if return_info:
        out += (mesh.layout(geometry=geometry),)
    if return_driven:
        out += (rigid,)
    return out[0] if len(out) == 1 else out


# =============================================================================
# Fields and plots tied to a mesh
# =============================================================================


def _split_reactions(mesh, x, geometry):
    """x without the appended reaction amplitudes (`gauge_border`), and those sources scaled by them."""
    n = mesh.n_columns(geometry=geometry)
    if x.size == n:
        return x, []
    src = reaction_sources(mesh, geometry=geometry)
    if x.size != n + len(src):
        raise ValueError(f"x has {x.size} entries; the mesh has {n} coefficients and {len(src)} reaction sources")
    return x[:n], [{"x": s["x"], "y": s["y"], "amplitude": s["amplitude"] * a} for s, a in zip(src, x[n:])]


def evaluate_fields(mesh, x, x_obs, y_obs, *, geometry, mu=None, nu=None, mu_field=None, use_numba=None,
                    background=None, completion=True, gravity=None, _stack=False):
    """Displacement and stress components at observation points from a solution x.

    Returns a dict: antiplane "uz", "sxz", "syz"; plane strain "ux", "uy", "sxx",
    "syy", "sxy" (arrays shaped like x_obs).

    completion : add the fields of the point sources that `solve` puts inside closed
        traction-only loops with a net load (`completion_sources`, from the mesh's boundary
        values). Default True, matching `solve`; False for a solution x not from `solve`.

    mu : the reference modulus passed to `solve` (default: the same default, 1 or that
        of `background`).
    mu_field : the true shear modulus at the observation points, which the stresses are
        scaled to (uniform nu):

        - None (default): from the mesh, `mesh.modulus_at(x, y)` (the material of the
          region each point is in). A mesh without moduli gives reference stresses.
        - a callable mu_field(x, y), or a number;
        - "reference": the stresses of the reference medium (mu), unscaled.

    background : the field passed to `solve`, added to give total fields.

    gravity : the gravity passed to `solve` (plane strain). The stresses are then the physical
        incremental stresses tau = sigma' + rho (g u_e + phi_1) I, with rho from `mesh.density_at`, u_e
        the vertical (radial) displacement and phi_1 the self-gravity potential.
    """
    shape = np.shape(x_obs)
    xo, yo = _obs(x_obs, y_obs)
    mu = _reference_mu(mu, background)
    gravity = _check_gravity(gravity, geometry, mesh)
    gshift = sg = None
    if gravity is not None:  # the gauge of `assemble` (absolute displacements under gravity)
        gshift = _gauged_kernels(mesh, gravity, geometry, mu, nu, use_numba)
        sg = _self_gravity_setup(mesh, gravity)
        if sg is not None:
            Uc = []
            for px_, py_ in ((sg["xm"], sg["ym"]), (sg["xp"], sg["yp"])):
                Uk, _, _ = get_kernels(px_, py_, mesh, geometry=geometry, mu=mu, nu=nu, use_numba=use_numba)
                Uc.append(Uk - gshift[None])
            sigma_rows = _surface_mass(sg, *Uc)
    # _stack (internal, the time series of `ViscoelasticOperator`): x holds one solution per row, and every
    # field gets a leading axis; the kernels are built once for all of them
    X = np.asarray(x, dtype=float)
    X = X.reshape(len(X), -1) if _stack else X.reshape(1, -1)
    n_t = len(X)
    split = [_split_reactions(mesh, xk, geometry) for xk in X]
    X = np.array([xk for xk, _ in split]).reshape(n_t, -1)
    names_u, names_s, _ = _COMPONENTS[geometry]
    if isinstance(mu_field, str):
        if mu_field != "reference":
            raise ValueError(f'mu_field must be None, a callable, a number or "reference", got {mu_field!r}')
        scale = 1.0
    elif mu_field is None:
        has_moduli = mesh.mu_minus is not None and mesh.mu_plus is not None
        scale = mesh.modulus_at(xo, yo) / mu if has_moduli else 1.0
    elif callable(mu_field):
        scale = np.asarray(mu_field(xo, yo), dtype=float) / mu
    else:
        scale = np.broadcast_to(np.asarray(mu_field, dtype=float), xo.shape) / mu
    # the background of each solution: the given field, its reaction sources (they differ between solutions)
    # and the completion sources
    comp = (completion_sources(mesh, geometry=geometry, mu=mu, nu=nu)
            if completion and mesh.bc_type is not None and mesh.mu_minus is not None else [])
    shared = not any(len(r) for _, r in split)
    bgs, bg_vals = [], []
    for _, reactions in (split[:1] if shared else split):
        f = _with_sources(background, reactions, geometry, mu, nu) if reactions else background
        f = _with_sources(f, comp, geometry, mu, nu)
        bgs.append(f)
        bg_vals.append(f(xo, yo) if f is not None else None)
    if shared:
        bgs, bg_vals = bgs * n_t, bg_vals * n_t
    # kernels in chunks of observation points (they hold n_obs x n_columns x 5 numbers and more while built)
    n_cols = max(X.shape[1], 1)
    chunk = max(256, int(_FIELD_CHUNK_BYTES // (8 * 5 * 3 * n_cols)))
    vals = {name: np.empty((n_t, len(xo))) for name in names_u + names_s}
    for a in range(0, max(len(xo), 1), chunk):
        sl = slice(a, a + chunk)
        U, S, _ = get_kernels(xo[sl], yo[sl], mesh, geometry=geometry, mu=mu, nu=nu, use_numba=use_numba)
        if gshift is not None:
            U = U - gshift[None]
        for K, names in ((U, names_u), (S, names_s)):
            for k, name in enumerate(names):
                Kk = kernel_matrix(K[:, :, k : k + 1])
                vals[name][:, sl] = (Kk @ X[0])[None] if n_t == 1 else (Kk @ X.T).T
    out = {}
    for name in names_u:
        out[name] = np.array([vals[name][t] + (bg_vals[t][name] if bg_vals[t] is not None else 0.0)
                              for t in range(n_t)])
    for name in names_s:
        out[name] = np.array([scale * (vals[name][t] + (bg_vals[t][name] if bg_vals[t] is not None else 0.0))
                              for t in range(n_t)])
    if gravity is not None:  # physical stress: tau = sigma' + chi I, chi = rho (g u_e + phi_1)
        gg, ex, ey = _gravity_field(gravity, xo, yo)
        ue = gg * (ex * out["ux"] + ey * out["uy"])  # (n_t, n_obs)
        if sg is not None:
            phi = sg["phi"](xo, yo)
            for t in range(n_t):
                sigma = sigma_rows @ X[t]
                if bgs[t] is not None:
                    fm, fp = bgs[t](sg["xm"], sg["ym"]), bgs[t](sg["xp"], sg["yp"])
                    sigma = sigma - (sg["rho_p"] * (sg["nx"] * fp["ux"] + sg["ny"] * fp["uy"])
                                     - sg["rho_m"] * (sg["nx"] * fm["ux"] + sg["ny"] * fm["uy"]))
                ue[t] = ue[t] + phi @ sigma
        chi = mesh.density_at(xo, yo)[None] * ue
        out["sxx"], out["syy"] = out["sxx"] + chi, out["syy"] + chi
    lead = (n_t,) if _stack else ()
    return {name: v.reshape(lead + shape) for name, v in out.items()}


def plot_mesh(mesh, ax=None, *, show_normals=True, show_moduli=True, offset=0.2, cmap="viridis"):
    """Plot the mesh and every shear modulus that enters the solve, for a visual check.

    Slip elements are black, force (interface) elements red; arrows are unit normals.
    With show_moduli, on one colour scale:

    - interface ("h") elements, and any element whose two sides differ: a dot on the
      -n and the +n side, `offset` element lengths off the element;
    - traction ("t", "t_local") elements with equal sides: one square at the centre,
      the modulus of the material that boundary belongs to.

    Elements with "s", "u" or "u_local" conditions are not marked (their rows do not use mu).
    Check that every closed polygon of "t" and "h" elements encloses one uniform
    modulus: a traction element's mu must equal the adjacent interface side.
    """
    import matplotlib.pyplot as plt

    els = mesh.els
    ax = ax or plt.gca()
    for e in range(mesh.n_els):
        colour = "k" if mesh.labels[e] == "s" else "tab:red"
        ax.plot([els.x1[e], els.x2[e]], [els.y1[e], els.y2[e]], "-", color=colour, lw=1.5)
    if show_normals:
        L = 2 * np.asarray(els.half_lengths)
        ax.quiver(els.x_centers, els.y_centers, els.x_normals * L * 0.4, els.y_normals * L * 0.4,
                  angles="xy", scale_units="xy", scale=1, width=0.003, color="0.4")
    if show_moduli and mesh.mu_minus is not None and mesh.mu_plus is not None:
        mm, mp = mesh.mu_minus, mesh.mu_plus
        if mesh.bc_type is not None:
            uses_mu = np.isin(mesh.bc_type, ("h", "t", "t_local")).any(axis=1)
        else:
            uses_mu = mesh.labels == "f"
        two = uses_mu & ((mesh.labels == "f") | (mm != mp))
        one = uses_mu & ~two
        L = 2 * np.asarray(els.half_lengths)
        xc, yc = np.asarray(els.x_centers), np.asarray(els.y_centers)
        nx, ny = np.asarray(els.x_normals), np.asarray(els.y_normals)
        vals = np.r_[mm[two], mp[two], mm[one]]
        if vals.size:
            norm = plt.Normalize(vals.min(), vals.max() if vals.max() > vals.min() else vals.min() + 1)
            sc = None
            if two.any():
                d = offset * L[two]
                sc = ax.scatter(np.r_[xc[two] - d * nx[two], xc[two] + d * nx[two]],
                                np.r_[yc[two] - d * ny[two], yc[two] + d * ny[two]],
                                c=np.r_[mm[two], mp[two]], cmap=cmap, norm=norm, s=14, zorder=3,
                                label=r"$\mu$ on the $-n$ / $+n$ side (interface)")
            if one.any():
                sc = ax.scatter(xc[one], yc[one], c=mm[one], cmap=cmap, norm=norm, s=22, marker="s",
                                edgecolors="k", linewidths=0.4, zorder=4,
                                label=r"$\mu$ of a traction boundary")
            plt.colorbar(sc, ax=ax, label=r"$\mu$")
            ax.legend(loc="best", fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    return ax


def plot_fields(mesh, x, *, geometry, mu=None, nu=None, xlim, ylim, n=(100, 100), components=None,
                derived=None, mu_field=None, mask=None, cmap="RdBu_r", levels=21, use_numba=None):
    """Evaluate the displacement and stress of a solution on a regular grid, and plot them.

    The quick way to look at a solution: `plot_fields` builds a grid of observation
    points, evaluates the fields there with `evaluate_fields`, and draws one filled
    contour plot per field component, stacked vertically, with the mesh on top. It
    also returns the fields on the grid, so you can make your own plots from them.
    For observation points that are not on a grid (a profile, a set of stations),
    call `evaluate_fields` directly.

    Parameters
    ----------
    mesh : Mesh
        The mesh that was solved.
    x : ndarray
        The solution of `solve(mesh, ...)`.
    geometry : {"antiplane", "planestrain"}
        As passed to `solve`.
    mu : float, optional
        Reference shear modulus. Pass the value given to `solve`, or leave it out if
        `solve` had none. The shear moduli of the materials come from the mesh.
    nu : float
        Poisson's ratio, as passed to `solve` (required in plane strain).
    xlim, ylim : (float, float)
        Extent of the grid, ``(min, max)`` in x and in y, in the units of the mesh
        coordinates. The plots show exactly this window.
    n : (int, int)
        **The number of observation points**: ``n[0]`` along x and ``n[1]`` along y,
        evenly spaced and including both ends of `xlim` and `ylim`. The grid spacing
        is ``(xlim[1] - xlim[0]) / (n[0] - 1)`` in x, and likewise in y. Use the same
        spacing in x and y, since the plots have an equal aspect ratio. Default
        ``(100, 100)``. For example, ``xlim=(-150, 300)``, ``ylim=(-120, 5)``,
        ``n=(181, 51)`` gives 181 x 51 = 9231 points, 2.5 apart in x and y.

        Cost: every grid point is evaluated against every basis function of the
        mesh, all at once. Memory is about 40 bytes per grid point per unknown in
        plane strain (24 in antiplane), where the number of unknowns is ``len(x)``.
        The example above with 986 unknowns needs about 360 MB. Halving the spacing
        quadruples the points. For larger grids, call `evaluate_fields` on parts of
        the grid in turn.
    components : list of str, optional
        The fields to plot, in order, one panel each. Default: all fields of the
        geometry:

        - antiplane: ``"uz"``, ``"sxz"``, ``"syz"``;
        - plane strain: ``"ux"``, ``"uy"``, ``"sxx"``, ``"syy"``, ``"sxy"``.

        Names from `derived` can be listed too.
    derived : dict, optional
        Extra quantities computed from the fields: ``{name: function}``. Each
        function takes the dict of fields (2-D arrays on the grid, keys as above) and
        returns an array of the same shape. They are computed in order, so one may use
        an earlier one. List a name in `components` to plot it. For example, the
        tension-positive mean stress in plane strain (``szz = nu (sxx + syy)``)::

            derived={"pressure": lambda f: (1 + nu) * (f["sxx"] + f["syy"]) / 3}

    mu_field : callable, number or "reference", optional
        The shear modulus the stresses are scaled to; see `evaluate_fields`. Default:
        each point takes the modulus of the material it lies in, from the mesh, so the
        stresses are true stresses.
    mask : callable, optional
        ``mask(X, Y) -> bool array``: **True where the fields are plotted**, False
        where they are hidden. X and Y are the 2-D grid coordinates. Use it to hide
        points outside the body, e.g. above a free surface given by a function
        ``topography(x)``::

            mask=lambda X, Y: Y < topography(X)

        The mask only affects the plots. The returned fields cover the whole grid.
    cmap : str
        Matplotlib colour map (default ``"RdBu_r"``).
    levels : int
        Number of contour levels (default 21). The colour scale of each panel is
        symmetric about zero, from ``-max|F|`` to ``+max|F|`` over the plotted
        (unmasked) points.
    use_numba : bool or None
        As in `get_kernels`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure, sized 7 wide by 3.2 per panel; resize it with
        ``fig.set_size_inches``.
    axes : ndarray of matplotlib.axes.Axes
        Shape ``(len(components), 1)``: panel i is ``axes[i, 0]``. Use it to add to
        the plots (e.g. a quiver of the displacement) or to change their limits and
        labels.
    fields : dict of ndarray
        Every field of the geometry, and every `derived` quantity, on the whole grid
        (whether plotted or not), each of shape ``(n[1], n[0])``, plus the grid
        coordinates ``"x"`` and ``"y"`` (the X and Y of ``np.meshgrid``).

    Notes
    -----
    - Grid points on or very close to an element can show spikes: displacement jumps
      across slip elements, stress is singular at element ends, and the
      tractions jump across force elements. Mask them, or shift the grid slightly so
      that no grid line runs exactly along an element.
    - A remote (background) field passed to `solve` is not added here. For total
      fields, call `evaluate_fields` with ``background=...``.

    Examples
    --------
    Displacement and shear stress near a fault under a free surface, with a quiver of
    the displacement on the first panel::

        fig, axes, f = bemcs.plot_fields(
            mesh, x, geometry="planestrain", nu=0.25,
            xlim=(-3, 3), ylim=(-3, 0), n=(121, 61),
            components=["ux", "sxy"], mask=lambda X, Y: Y < 0,
        )
        skip = (slice(None, None, 6), slice(None, None, 6))
        axes[0, 0].quiver(f["x"][skip], f["y"][skip], f["ux"][skip], f["uy"][skip])
    """
    import matplotlib.pyplot as plt

    X, Y = np.meshgrid(np.linspace(*xlim, n[0]), np.linspace(*ylim, n[1]))
    fields = evaluate_fields(mesh, x, X, Y, geometry=geometry, mu=mu, nu=nu, mu_field=mu_field, use_numba=use_numba)
    for name, fn in (derived or {}).items():
        fields[name] = fn(fields)
    names = components or list(fields)
    hide = np.zeros(X.shape, bool) if mask is None else ~np.asarray(mask(X, Y), bool)
    fig, axes = plt.subplots(len(names), 1, figsize=(7, 3.2 * len(names)), squeeze=False)
    els = mesh.els
    for ax, name in zip(axes[:, 0], names):
        F = np.where(hide, np.nan, fields[name])
        vmax = np.nanmax(np.abs(F)) or 1.0
        im = ax.contourf(X, Y, F, levels=np.linspace(-vmax, vmax, levels), cmap=cmap, extend="both")
        for e in range(mesh.n_els):
            ax.plot([els.x1[e], els.x2[e]], [els.y1[e], els.y2[e]], "k-", lw=0.8)
        fig.colorbar(im, ax=ax, label=name)
        ax.set_title(name)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")
    fields.update(x=X, y=Y)
    fig.tight_layout()
    return fig, axes, fields


# =============================================================================
# Green's functions of a whole mesh
# =============================================================================

_GF_BASIS = {"slip": "hat", "force": "hat"}
_MEAN_WEIGHTS = np.array([3 / 8, 1 / 4, 3 / 8])  # element average of the quadratic slip nodes


@dataclass
class GreensFunctions:
    """Green's functions of a mesh, from `get_greens_functions`.

    One source (column) per slip hat of the fault, per slip component (antiplane: z; plane
    strain: 0 = shear along the element, 1 = normal/opening): that hat with unit amplitude,
    alone. A one-ring hat is a smooth, non-negative bump over three elements: 1 at the centre
    of its centre element, 0 with zero slope at its two outer nodes. Every other boundary
    condition is homogeneous ("t"/"u" values 0, "h" interfaces continuous). For hat
    amplitudes `a` (one per source), the fields are `fields[name] @ a`, or simply `gf(a)`.
    Neighbouring hats overlap (a hat is 1/6 at its neighbours' centres), so the amplitudes are
    not the slip at the hat centres; `amplitudes(slip)` converts slip values at the sources'
    collocation points (what a mesh file prescribes) into amplitudes.

    Attributes
    ----------
    sources : dict of arrays (n_sources,)
        "element" (global index of the hat's centre element), "component", and "x", "y"
        (the hat's collocation point, the centre of its centre element).
    fault_elements : (n_fault,) int
        Global indices of the elements with prescribed slip ("s"), the fault.
    slip_average : (n_fault, pe, n_sources)
        Average slip on each fault element for each source, in the element's local frame
        (antiplane pe = 1; plane strain: shear, normal). What a unit source looks like as
        the per-element slip most geophysical codes use.
    slip_coefficients : (n_fault, 3, pe, n_sources)
        The quadratic slip coefficients (element nodes) on each fault element, for each
        source (see `bemcs.slip_functions`).
    fields : dict name -> (n_obs, n_sources)
        Displacement ("uz" or "ux", "uy") and true stress ("sxz", "syz" or "sxx", "syy",
        "sxy") at the observation points (flattened) per unit source.
    matrix, rhs, rows : the BEM system A X = rhs (one column of rhs per source) and the row
        table of `assemble`.
    coefficients : (n_columns, n_sources)
        X: every BEM coefficient (slip and force, `mesh.layout`) for each source.
    point_slip : (n_sources, n_sources)
        Slip at each source's collocation point (rows) for unit amplitude of each source
        (columns), in the source's component: 1 on the diagonal, the hat overlap next to it.
    """

    geometry: str
    mesh: object
    x_obs: np.ndarray
    y_obs: np.ndarray
    obs_shape: tuple
    sources: dict
    fault_elements: np.ndarray
    slip_average: np.ndarray
    slip_coefficients: np.ndarray
    fields: dict
    matrix: np.ndarray
    rhs: np.ndarray
    coefficients: np.ndarray
    rows: dict
    point_slip: np.ndarray

    @property
    def n_sources(self):
        return len(self.sources["element"])

    def __call__(self, amplitudes):
        """Fields (shaped like the observation points) for hat amplitudes (n_sources,)."""
        a = np.asarray(amplitudes, dtype=float).ravel()
        if a.size != self.n_sources:
            raise ValueError(f"amplitudes has {a.size} entries, there are {self.n_sources} sources")
        return {name: (K @ a).reshape(self.obs_shape) for name, K in self.fields.items()}

    def amplitudes(self, slip):
        """Hat amplitudes whose slip at the sources' collocation points equals `slip`
        (n_sources,), e.g. a slip profile sampled at `sources["x"], sources["y"]`."""
        return np.linalg.solve(self.point_slip, np.asarray(slip, dtype=float).ravel())

    def solution(self, amplitudes):
        """The BEM coefficient vector x for hat amplitudes (as `solve` returns it), e.g. for
        `mesh.values_on_elements(x, ...)`."""
        return self.coefficients @ np.asarray(amplitudes, dtype=float).ravel()

    def tractions(self, nx, ny, sx=None, sy=None, index=None):
        """Traction kernels sigma . n (true stresses) at observation points, on planes with unit
        normal (nx, ny) given per point, e.g. the fault's normal at points on the fault: the
        stress-interaction kernels of earthquake-cycle models (`traction_kernels`).

        Parameters
        ----------
        nx, ny : array_like
            Unit normal of the plane at each selected observation point.
        sx, sy : array_like, optional
            Unit tangent (plane strain): returns the traction in the local frame.
        index : index array or slice, optional
            Which observation points (into the flattened points; default all), matching the
            length of nx, ny.

        Returns
        -------
        ndarray
            Antiplane (n, n_sources). Plane strain (n, 2, n_sources): global (tx, ty), or with
            the tangent, local (shear = t . s, normal = t . n). For hat amplitudes a, the
            tractions are ``K @ a``.
        """
        names = _COMPONENTS[self.geometry][1]
        missing = [n for n in names if n not in self.fields]
        if missing:
            raise ValueError(f"tractions need the stress components {list(names)}; {missing} were not computed")
        idx = slice(None) if index is None else index
        S = np.stack([self.fields[n][idx] for n in names], axis=2)  # (n, n_sources, n_comp)
        if self.geometry == "antiplane":
            return traction_kernels(S, nx, ny)[:, :, 0]
        T = traction_kernels(S[..., None], nx, ny, sx, sy)  # (n, n_sources, 2, 1)
        return T[..., 0].transpose(0, 2, 1)

    def __repr__(self):
        return (f"GreensFunctions({self.geometry}: {self.n_sources} sources on {len(self.fault_elements)} "
                f"fault elements, {self.x_obs.size} observation points, fields {list(self.fields)})")


def _gf_mesh(mesh, connectivity, basis):
    """A Mesh from a Mesh or a mesh file, with connectivity given as None, a dict
    {"slip": ..., "force": ...}, or one or more files whose kind is inferred."""
    if isinstance(mesh, Mesh):
        if connectivity is not None or basis is not None:
            raise ValueError("connectivity and basis are given with the mesh file; a Mesh already has them")
        return mesh
    basis = dict(_GF_BASIS, **(basis or {}))
    if connectivity is None or isinstance(connectivity, dict):
        conn = connectivity
    else:
        paths = [connectivity] if isinstance(connectivity, (str, os.PathLike)) else list(connectivity)
        plain = Mesh.from_csv(mesh, basis=basis)
        conn = {}
        for p in paths:
            c, bc = _read_connectivity(p)
            centre = c[:, 1]
            if bc is not None:
                kind = "force" if (bc[0] == "h").all() else "slip"
            else:
                labels = set(plain.labels[centre].tolist())
                if len(labels) != 1:
                    raise ValueError(f"{p}: the centre elements are of both source types; pass "
                                     "connectivity={'slip': ..., 'force': ...}")
                kind = "slip" if labels == {"s"} else "force"
            if kind in conn:
                raise ValueError(f"two {kind} connectivity files given: {conn[kind]} and {p}")
            conn[kind] = p
    return Mesh.from_csv(mesh, basis=basis, connectivity=conn)


def get_greens_functions(mesh, x_obs, y_obs, *, geometry, nu=None, connectivity=None, basis=None,
                         mu_obs=None, components=None, use_numba=None, solver="auto"):
    """Green's functions of a heterogeneous mesh: the displacement and stress at observation
    points due to each slip hat of the fault (unit amplitude), with everything else (free
    surfaces, clamped boundaries, material interfaces) solved for.

    Example::

        gf = bemcs.get_greens_functions("mesh.csv", x_obs, y_obs, geometry="planestrain", nu=0.25)
        gf.fields["uy"]          # (n_obs, n_sources): uy for unit slip at each source
        gf.slip_average          # (n_fault, 2, n_sources): what each source is, per element
        u = gf(a)                # fields for hat amplitudes a, one per source
        u = gf(gf.amplitudes(s)) # ... or for slip s at the sources' collocation points

    Parameters
    ----------
    mesh : str, path or Mesh
        A mesh file (`Mesh.from_csv`: geometry, moduli, boundary conditions) or a Mesh.
        Elements with prescribed slip ("s") are the fault: each slip hat centred on one of
        them is a source (one per component in plane strain). Their slip values, and the
        values on "t"/"u" elements, are ignored: those conditions are made homogeneous.
    x_obs, y_obs : array_like
        Observation points (any shape; the fields are flattened to n_obs rows).
    geometry : {"antiplane", "planestrain"}
    nu : float
        Poisson's ratio (plane strain).
    connectivity : optional, with a mesh file
        None: bemcs builds the patches (one-ring slip hats, including triple junctions;
        force hats, one per force element, with free ends at chain ends, junctions and crossings). Otherwise one
        connectivity file, a list of files (the slip or force kind of each is inferred), or
        {"slip": path, "force": path}.
    basis : dict, optional, with a mesh file
        Default {"slip": "hat", "force": "hat"}; e.g. {"force": "trapezoid"} (force hats take no connectivity
        file).
    mu_obs : optional
        Shear modulus at the observation points that the stresses are scaled to:
        None (default) from the mesh (`Mesh.modulus_at`), a callable mu(x, y), a number,
        or "reference" for the stresses of the unit reference medium.
    components : sequence of str, optional
        The field components to return (default all), to save memory on large problems.
    solver : see `solve`.

    Returns
    -------
    GreensFunctions
        `fields`, `sources`, `slip_average`, `slip_coefficients`, `matrix`, `coefficients`,
        ... (see `GreensFunctions`).

    Notes
    -----
    The BEM matrix does not depend on the source: it is assembled and factorised once,
    and all sources are solved together (one right-hand side each). The moduli come from
    the mesh; the kernels use a unit reference modulus, which cancels.
    """
    if geometry not in _GEOMETRIES:
        raise ValueError(f"geometry must be one of {_GEOMETRIES}, got {geometry!r}")
    mesh = _gf_mesh(mesh, connectivity, basis)
    if mesh.bc_type is None:
        raise ValueError("the mesh has no boundary conditions (BC columns in the mesh or connectivity files)")
    pe = 1 if geometry == "antiplane" else 2
    A, _, rows = assemble(mesh, geometry=geometry, mu=1.0, nu=nu, use_numba=use_numba, _stacklevel=4)
    bad = ~np.isfinite(A).all(axis=1)
    if bad.any():
        raise FloatingPointError(
            f"kernels are not finite at the collocation point(s) of element(s) "
            f"{sorted(set(rows['element'][bad].tolist()))}: a node of another fault lies on a collocation point")
    src = np.flatnonzero(rows["type"] == "s")
    if not len(src):
        raise ValueError("the mesh has no prescribed-slip ('s') conditions: no sources")
    # the hat (column of the system) of each source: centre element and slip direction
    lay = mesh.layout(geometry=geometry)
    dirs = ("z",) if pe == 1 else ("t", "n")
    hat = np.empty(len(src), dtype=int)
    for j, (e, c) in enumerate(zip(rows["element"][src], rows["component"][src])):
        col = np.flatnonzero((lay.kind == "slip") & (lay.element == e) & (lay.direction == dirs[int(c) % pe]))
        if len(col) != 1:
            raise ValueError(f"no single slip hat centred on element {e}: get_greens_functions needs the "
                             "hat slip basis")
        hat[j] = col[0]
    M = A[np.ix_(src, hat)]  # slip at source i's collocation point from hat j
    # unit amplitude of hat j: the "s" rows hold M[:, j], every other row 0
    B = np.zeros((A.shape[0], len(src)))
    B[src, :] = M
    X = _linear_solve(A, B, solver, stacklevel=2)
    if X.ndim == 1:
        X = X[:, None]
    sources = {"element": rows["element"][src].astype(int), "component": rows["component"][src].astype(int),
               "x": np.asarray(rows["x"], float)[src], "y": np.asarray(rows["y"], float)[src]}

    # slip on the fault for each source: quadratic element coefficients and averages
    sub, s_idx, _ = mesh.subset("slip")
    a = X[mesh.columns("slip", geometry=geometry), :]
    if mesh.basis["slip"] != _ELEMENT_BASIS["slip"]:
        T = mesh.transform("slip", geometry=geometry)
        a = T @ a if pe == 1 else np.einsum("slbm,bmj->slj", T, a.reshape(-1, 2, a.shape[1])).reshape(-1, a.shape[1])
    coef = a.reshape(len(s_idx), 3, pe, -1)
    fault = np.flatnonzero((mesh.bc_type == "s").any(axis=1) & (mesh.labels == "s"))
    pos = np.searchsorted(s_idx, fault)
    slip_coefficients = coef[pos]
    slip_average = np.einsum("k,ekcj->ecj", _MEAN_WEIGHTS, slip_coefficients)

    # fields at the observation points
    shape = np.shape(x_obs)
    xo, yo = _obs(x_obs, y_obs)
    names_u, names_s, _ = _COMPONENTS[geometry]
    names = names_u + names_s if components is None else tuple(components)
    unknown = sorted(set(names) - set(names_u + names_s))
    if unknown:
        raise ValueError(f"unknown components {unknown}; choose from {names_u + names_s}")
    U, S, _ = get_kernels(xo, yo, mesh, geometry=geometry, mu=1.0, nu=nu, use_numba=use_numba)
    if any(n in names_s for n in names):
        if isinstance(mu_obs, str):
            if mu_obs != "reference":
                raise ValueError(f'mu_obs must be None, a callable, a number or "reference", got {mu_obs!r}')
            scale = np.ones(xo.size)
        elif mu_obs is None:
            scale = mesh.modulus_at(xo, yo) if mesh.mu_minus is not None and mesh.mu_plus is not None \
                else np.ones(xo.size)
        elif callable(mu_obs):
            scale = np.asarray(mu_obs(xo, yo), dtype=float) * np.ones(xo.size)
        else:
            scale = np.broadcast_to(np.asarray(mu_obs, dtype=float), xo.shape)
    fields = {}
    for k, name in enumerate(names_u):
        if name in names:
            fields[name] = kernel_matrix(U[:, :, k : k + 1]) @ X
    for k, name in enumerate(names_s):
        if name in names:
            fields[name] = scale[:, None] * (kernel_matrix(S[:, :, k : k + 1]) @ X)
    return GreensFunctions(geometry=geometry, mesh=mesh, x_obs=xo, y_obs=yo, obs_shape=shape, sources=sources,
                           fault_elements=fault, slip_average=slip_average, slip_coefficients=slip_coefficients,
                           fields=fields, matrix=A, rhs=B, coefficients=X, rows=rows, point_slip=M)
