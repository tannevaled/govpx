//go:build goexperiment.simd && amd64 && !purego

package dsp

import (
	"bytes"
	"testing"

	"github.com/thesyncim/govpx/internal/pixel"
)

// macroEdgeFixture fills a buffer with data that makes the macroblock-edge
// filter fire: smooth ramps with a step across the edge, small noise, and
// saturating extremes, rather than uniform random bytes that fail the mask.
func macroEdgeFixture(buf []byte, next func() byte, kind int) {
	base := int(next())
	for i := range buf {
		switch kind % 4 {
		case 0: // pure noise
			buf[i] = next()
		case 1: // flat plus small noise
			buf[i] = byte(base) + next()%5
		case 2: // noise around the saturation rails
			if next()&1 == 0 {
				buf[i] = next() % 6
			} else {
				buf[i] = 255 - next()%6
			}
		default: // ramp with noise
			buf[i] = byte(base + i%8*3 + int(next()%4))
		}
	}
}

// The unfused macroblock-edge entry points must match the scalar port byte for
// byte, including every byte outside the modified window.
func TestMacroEdgeSIMDMatchesScalar(t *testing.T) {
	if !pixel.Enabled {
		t.Skip("native SIMD unavailable")
	}
	seed := uint32(0x6a09e667)
	next := func() byte { seed = seed*1664525 + 1013904223; return byte(seed >> 24) }
	limitSets := [][3]byte{{0, 0, 0}, {1, 1, 0}, {8, 4, 0}, {40, 17, 9}, {64, 33, 32}, {128, 96, 64}, {200, 63, 255}, {254, 255, 7}}
	changed := 0
	for _, vertical := range []bool{false, true} {
		for _, stride := range []int{16, 17, 24, 33, 64} {
			for align := range 4 {
				for trial := range 24 {
					original := make([]byte, align+16*stride+16)
					macroEdgeFixture(original, next, trial)
					for _, lim := range limitSets {
						got, want := bytes.Clone(original), bytes.Clone(original)
						bl, l, th := lim[0], lim[1], lim[2]
						if vertical {
							mbLoopFilterVerticalEdgeDispatch(got[align:], stride, bl, l, th, 2)
							mbLoopFilterVerticalEdgeScalar(want[align:], stride, bl, l, th, 2)
						} else {
							mbLoopFilterHorizontalEdgeDispatch(got[align:], stride, bl, l, th, 2)
							mbLoopFilterHorizontalEdgeScalar(want[align:], stride, bl, l, th, 2)
						}
						if !bytes.Equal(got, want) {
							t.Fatalf("vertical=%v stride=%d align=%d trial=%d limits=%v", vertical, stride, align, trial, lim)
						}
						if !bytes.Equal(got, original) {
							changed++
						}
					}
				}
			}
		}
	}
	if changed == 0 {
		t.Fatal("fixtures did not exercise any active filter")
	}
}

func FuzzMacroEdgeVerticalSIMDMatchesScalar(f *testing.F) {
	f.Add([]byte{1, 2, 3, 4, 5, 6, 7, 8}, byte(40), byte(17), byte(9))
	f.Add(bytes.Repeat([]byte{120, 121, 122, 130, 131, 132, 133, 134}, 4), byte(254), byte(255), byte(0))
	f.Fuzz(func(t *testing.T, data []byte, bl, l, th byte) {
		if !pixel.Enabled || len(data) == 0 {
			t.Skip()
		}
		const stride = 24
		original := make([]byte, 16*stride)
		for i := range original {
			original[i] = data[i%len(data)] + byte(i/len(data))
		}
		got, want := bytes.Clone(original), bytes.Clone(original)
		mbLoopFilterVerticalEdgeDispatch(got, stride, bl, l, th, 2)
		mbLoopFilterVerticalEdgeScalar(want, stride, bl, l, th, 2)
		if !bytes.Equal(got, want) {
			t.Fatalf("limits=%d,%d,%d", bl, l, th)
		}
	})
}

func BenchmarkMacroEdgeVertical16(b *testing.B) {
	if !pixel.Enabled {
		b.Skip("native SIMD unavailable")
	}
	const stride = 64
	seed := uint32(0x510e527f)
	next := func() byte { seed = seed*1664525 + 1013904223; return byte(seed >> 24) }
	buf := make([]byte, 16*stride)
	macroEdgeFixture(buf, next, 3)
	work := make([]byte, len(buf))
	b.SetBytes(16 * 8)
	for b.Loop() {
		copy(work, buf)
		mbLoopFilterVerticalEdgeDispatch(work, stride, 80, 40, 8, 2)
	}
}
