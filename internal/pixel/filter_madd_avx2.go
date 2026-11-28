//go:build goexperiment.simd && amd64 && !purego

package pixel

import (
	"encoding/binary"
	"simd/archsimd"
)

// Horizontal 8-tap convolution with VPMADDUBSW, the instruction libvpx's
// vpx_filter_block1d*_h8 kernels are built around (vpx_dsp/x86/
// vpx_subpixel_8t_intrin_avx2.c, vpx_subpixel_8t_intrin_ssse3.c, whose
// convolve8_8_ssse3 in convolve_ssse3.h adds x0+x2 and x1+x3, folds the 64
// rounding constant in early and saturates only on the last add; this kernel
// proves the same exactness per tap set instead of assuming it).
//
// A load at p+2m holds, in 16-bit lane j, the byte pair (p[2m+2j], p[2m+2j+1]).
// Multiplying that pair by the tap pair (t[2m], t[2m+1]) and adding the two
// products gives, for output x = 2j, the part of its sum that taps 2m and 2m+1
// contribute. Four loads at p, p+2, p+4, p+6 therefore give the even outputs,
// four loads at p+1, p+3, p+5, p+7 the odd ones, with no widening and no
// byte shuffles. The two results are rounded, shifted and clamped to bytes in
// their 16-bit lanes, then merged as even | odd<<8, which is already the
// interleaved byte order of the output row.

// maddPairs returns the four tap pairs packed little endian for VPMADDUBSW and
// whether the kernel is exact for these taps.
//
// Exactness: each pair sum must fit in int16 without saturating, and the
// accumulation order (outer pair 0 + pair 3, then the smaller of pairs 1 and
// 2, then the rounding constant, then the larger) must keep every partial sum
// but the last inside int16. The last add may saturate at the top: a true sum
// of 32768 or more rounds to a value above 255 and clamps to 255, as does the
// saturated 32767. Saturation at the bottom is excluded by the same interval
// check, so the result always equals clamp((sum+64)>>7, 0, 255).
func maddPairs(taps []int16) (pairs [4]uint16, ok bool) {
	if len(taps) != 8 {
		return pairs, false
	}
	var lo, hi [4]int
	for m := range 4 {
		a, b := int(taps[2*m]), int(taps[2*m+1])
		if a < -128 || a > 127 || b < -128 || b > 127 {
			return pairs, false
		}
		pairs[m] = uint16(uint8(int8(a))) | uint16(uint8(int8(b)))<<8
		lo[m] = 255 * (min(a, 0) + min(b, 0))
		hi[m] = 255 * (max(a, 0) + max(b, 0))
		if lo[m] < -32768 || hi[m] > 32767 {
			return pairs, false
		}
	}
	s1lo, s1hi := lo[0]+lo[3], hi[0]+hi[3]
	if s1lo < -32768 || s1hi > 32767 {
		return pairs, false
	}
	s2lo, s2hi := s1lo+min(lo[1], lo[2])+64, s1hi+min(hi[1], hi[2])+64
	if s2lo < -32768 || s2hi > 32767 {
		return pairs, false
	}
	if s2lo+max(lo[1], lo[2]) < -32768 {
		return pairs, false
	}
	return pairs, true
}

// filterHorizMadd runs the horizontal pass for step == 1 and w%16 == 0.
func filterHorizMadd(src []byte, ss int, dst []byte, ds, w, h int, taps []int16) bool {
	if w <= 0 || w%16 != 0 || h <= 0 || ss < 0 || ds < 0 {
		return false
	}
	pairs, ok := maddPairs(taps)
	if !ok {
		return false
	}
	_ = src[(h-1)*ss+w-1+7]
	_ = dst[(h-1)*ds+w-1]
	defer archsimd.ClearAVXUpperBits()

	var c [4]archsimd.Int8x16
	var c2 [4]archsimd.Int8x32
	for m := range 4 {
		c[m] = archsimd.BroadcastUint16x8(pairs[m]).ReshapeToUint8s().BitsToInt8()
		c2[m] = archsimd.BroadcastUint16x16(pairs[m]).ReshapeToUint8s().BitsToInt8()
	}
	bias := archsimd.BroadcastInt16x8(64)
	zero := archsimd.LoadInt16x8Array(&packZero16)
	max255 := archsimd.BroadcastInt16x8(255)
	bias2 := archsimd.BroadcastInt16x16(64)
	zero2 := archsimd.LoadInt16x16Array(&packZero16x16)
	max2552 := archsimd.BroadcastInt16x16(255)

	for y := range h {
		in := src[y*ss:]
		out := dst[y*ds:]
		x := 0
		for ; x+32 <= w; x += 32 {
			p := in[x:]
			e0 := archsimd.LoadUint8x32(p).DotProductPairsSaturated(c2[0])
			e1 := archsimd.LoadUint8x32(p[2:]).DotProductPairsSaturated(c2[1])
			e2 := archsimd.LoadUint8x32(p[4:]).DotProductPairsSaturated(c2[2])
			e3 := archsimd.LoadUint8x32(p[6:]).DotProductPairsSaturated(c2[3])
			o0 := archsimd.LoadUint8x32(p[1:]).DotProductPairsSaturated(c2[0])
			o1 := archsimd.LoadUint8x32(p[3:]).DotProductPairsSaturated(c2[1])
			o2 := archsimd.LoadUint8x32(p[5:]).DotProductPairsSaturated(c2[2])
			o3 := archsimd.LoadUint8x32(p[7:]).DotProductPairsSaturated(c2[3])
			e := e0.AddSaturated(e3).AddSaturated(e1.Min(e2)).AddSaturated(bias2).AddSaturated(e1.Max(e2))
			o := o0.AddSaturated(o3).AddSaturated(o1.Min(o2)).AddSaturated(bias2).AddSaturated(o1.Max(o2))
			e = e.ShiftAllRight(7).Max(zero2).Min(max2552)
			o = o.ShiftAllRight(7).Max(zero2).Min(max2552)
			e.Or(o.ShiftAllLeft(8)).ToBits().ReshapeToUint8s().Store(out[x:])
		}
		for ; x+16 <= w; x += 16 {
			p := in[x:]
			e0 := archsimd.LoadUint8x16(p).DotProductPairsSaturated(c[0])
			e1 := archsimd.LoadUint8x16(p[2:]).DotProductPairsSaturated(c[1])
			e2 := archsimd.LoadUint8x16(p[4:]).DotProductPairsSaturated(c[2])
			e3 := archsimd.LoadUint8x16(p[6:]).DotProductPairsSaturated(c[3])
			o0 := archsimd.LoadUint8x16(p[1:]).DotProductPairsSaturated(c[0])
			o1 := archsimd.LoadUint8x16(p[3:]).DotProductPairsSaturated(c[1])
			o2 := archsimd.LoadUint8x16(p[5:]).DotProductPairsSaturated(c[2])
			o3 := archsimd.LoadUint8x16(p[7:]).DotProductPairsSaturated(c[3])
			e := e0.AddSaturated(e3).AddSaturated(e1.Min(e2)).AddSaturated(bias).AddSaturated(e1.Max(e2))
			o := o0.AddSaturated(o3).AddSaturated(o1.Min(o2)).AddSaturated(bias).AddSaturated(o1.Max(o2))
			e = e.ShiftAllRight(7).Max(zero).Min(max255)
			o = o.ShiftAllRight(7).Max(zero).Min(max255)
			e.Or(o.ShiftAllLeft(8)).ToBits().ReshapeToUint8s().Store(out[x:])
		}
	}
	return true
}

var packZero16x16 [16]int16

// madd8Shuffles[m] gathers, for the eight outputs of one 16-byte load, the byte
// pairs (p[j+2m], p[j+2m+1]) that tap pair m multiplies: word j of the result
// belongs to output j.
var madd8Shuffles = [4][16]int8{
	{0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8},
	{2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10},
	{4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12},
	{6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14},
}

// filterHorizMadd8 runs the horizontal pass for step == 1 and w == 4 or w%8 == 0,
// eight outputs per 16-byte load.
func filterHorizMadd8(src []byte, ss int, dst []byte, ds, w, h int, taps []int16) bool {
	if w <= 0 || (w != 4 && w%8 != 0) || h <= 0 || ss < 0 || ds < 0 {
		return false
	}
	pairs, ok := maddPairs(taps)
	if !ok {
		return false
	}
	if len(src) < (h-1)*ss+max(w-8, 0)+16 || len(dst) < (h-1)*ds+w {
		return false
	}
	defer archsimd.ClearAVXUpperBits()
	var c, idx [4]archsimd.Int8x16
	for m := range 4 {
		c[m] = archsimd.BroadcastUint16x8(pairs[m]).ReshapeToUint8s().BitsToInt8()
		idx[m] = archsimd.LoadInt8x16Array(&madd8Shuffles[m])
	}
	bias := archsimd.BroadcastInt16x8(64)
	for y := range h {
		in := src[y*ss:]
		out := dst[y*ds:]
		for x := 0; x < w; x += 8 {
			v := archsimd.LoadUint8x16(in[x:])
			x0 := v.PermuteOrZero(idx[0]).DotProductPairsSaturated(c[0])
			x1 := v.PermuteOrZero(idx[1]).DotProductPairsSaturated(c[1])
			x2 := v.PermuteOrZero(idx[2]).DotProductPairsSaturated(c[2])
			x3 := v.PermuteOrZero(idx[3]).DotProductPairsSaturated(c[3])
			s := x0.AddSaturated(x3).AddSaturated(x1.Min(x2)).AddSaturated(bias).AddSaturated(x1.Max(x2))
			b := packBytes(s.ShiftAllRight(7))
			if w == 4 {
				binary.LittleEndian.PutUint32(out, b.ReshapeToUint32s().GetElem(0))
			} else {
				storeBytes8(out[x:], b)
			}
		}
	}
	return true
}
