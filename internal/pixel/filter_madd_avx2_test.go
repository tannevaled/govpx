//go:build goexperiment.simd && amd64 && !purego

package pixel

import (
	"bytes"
	"math/rand/v2"
	"testing"

	"github.com/thesyncim/govpx/internal/vp9/tables"
)

// maddInputs fills a w+7 wide, h row source: random bytes, flat 0 and 255, and
// for each of the eight window phases the sign pattern of taps (255 where the
// tap is positive, 0 where negative, and the opposite), which drives the sums
// to their extremes.
func maddInputs(r *rand.Rand, taps []int16, rows, cols int) [][]byte {
	var out [][]byte
	mk := func(f func(i int) byte) []byte {
		b := make([]byte, rows*cols)
		for i := range b {
			b[i] = f(i % cols)
		}
		return b
	}
	out = append(out,
		mk(func(int) byte { return byte(r.Uint32()) }),
		mk(func(int) byte { return 0 }),
		mk(func(int) byte { return 255 }),
	)
	for phase := range 8 {
		for _, inv := range []bool{false, true} {
			out = append(out, mk(func(i int) byte {
				k := ((i-phase)%8 + 8) % 8
				hi := taps[k] > 0
				if inv {
					hi = !hi
				}
				if hi {
					return 255
				}
				return 0
			}))
		}
	}
	return out
}

func checkMadd(t *testing.T, name string, r *rand.Rand, taps []int16) (used bool) {
	t.Helper()
	for _, w := range []int{4, 8, 16, 24, 32, 48, 64} {
		kernel := filterHorizMadd
		if w%16 != 0 {
			kernel = filterHorizMadd8
		}
		const h = 5
		ss, ds := w+16, w+5
		for _, src := range maddInputs(r, taps, h, ss) {
			want := make([]byte, h*ds)
			got := make([]byte, h*ds)
			FilterScalar(src, ss, want, ds, w, h, 1, taps)
			if !kernel(src, ss, got, ds, w, h, taps) {
				return false
			}
			used = true
			for y := range h {
				if !bytes.Equal(want[y*ds:y*ds+w], got[y*ds:y*ds+w]) {
					t.Fatalf("%s w=%d row %d: taps %v\nwant %v\ngot  %v", name, w, y, taps, want[y*ds:y*ds+w], got[y*ds:y*ds+w])
				}
			}
		}
	}
	return used
}

func TestFilterHorizMaddMatchesScalar(t *testing.T) {
	if !Enabled {
		t.Skip("native SIMD is not enabled")
	}
	r := rand.New(rand.NewPCG(0x8d1, 0x77))
	kernels := map[string]*[16][8]int16{
		"regular": &tables.SubPelFilters8,
		"sharp":   &tables.SubPelFilters8s,
		"smooth":  &tables.SubPelFilters8lp,
		"four":    &tables.SubPelFilters4,
		"bilin":   &tables.BilinearFilters,
	}
	for name, k := range kernels {
		used := 0
		for phase := range 16 {
			taps := k[phase][:]
			if checkMadd(t, name, r, taps) {
				used++
			}
		}
		t.Logf("%s: %d of 16 phases ran the maddubs kernel", name, used)
		if name != "bilin" && used < 15 {
			t.Errorf("%s: only %d of 16 phases use the maddubs kernel", name, used)
		}
	}
}

// Random tap sets that satisfy maddPairs' interval proof must be exact too.
func TestFilterHorizMaddRandomTaps(t *testing.T) {
	if !Enabled {
		t.Skip("native SIMD is not enabled")
	}
	r := rand.New(rand.NewPCG(5, 6))
	used := 0
	for range 4000 {
		taps := make([]int16, 8)
		for i := range taps {
			taps[i] = int16(r.IntN(256) - 128)
		}
		if _, ok := maddPairs(taps); !ok {
			continue
		}
		used++
		checkMadd(t, "random", r, taps)
	}
	t.Logf("%d random tap sets exercised", used)
	if used == 0 {
		t.Fatal("no random tap set passed the exactness check")
	}
}

func TestFilterHorizMaddRefusals(t *testing.T) {
	var src, dst [16 * 24]byte
	for _, taps := range [][]int16{
		{0, 0, 0, 128, 0, 0, 0, 0},
		{0, 0, 0, 0, 0, 0, 0},
		{127, 127, 127, 127, 127, 127, 127, 127},
	} {
		if filterHorizMadd(src[:], 24, dst[:], 16, 16, 4, taps) {
			t.Errorf("taps %v accepted", taps)
		}
	}
	taps := []int16{0, 1, -5, 126, 8, -3, 1, 0}
	if filterHorizMadd(src[:], 24, dst[:], 16, 8, 4, taps) {
		t.Error("w=8 accepted")
	}
}
