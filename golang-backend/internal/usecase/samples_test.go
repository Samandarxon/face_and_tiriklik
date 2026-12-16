package usecase

import (
	"context"
	"testing"
	"time"

	"github.com/face_detecting_microservice/golang-backend/internal/domain"
)

func galleryRepo() *fakeRepo {
	r := newFakeRepo()
	t0 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	r.samples = map[string][]domain.Sample{
		"P1": {
			{ID: "s-new", CreatedAt: t0.Add(2 * time.Hour)},
			{ID: "main", CreatedAt: t0.Add(time.Hour), Main: true},
			{ID: "s-old", CreatedAt: t0},
		},
	}
	return r
}

// Asosiy vektor birinchi, galereya yaratilish tartibida.
func TestSamplesMainFirstThenByTime(t *testing.T) {
	got, err := NewDirectory(galleryRepo()).Samples(context.Background(), "P1")
	if err != nil {
		t.Fatalf("Samples: %v", err)
	}
	want := []string{"main", "s-old", "s-new"}
	for i, id := range want {
		if got[i].ID != id {
			t.Fatalf("tartib %v, kutilgan %v", got, want)
		}
	}
}

func TestDeleteSampleRemovesGallerySample(t *testing.T) {
	repo := galleryRepo()
	if err := NewDirectory(repo).DeleteSample(context.Background(), "P1", "s-old"); err != nil {
		t.Fatalf("DeleteSample: %v", err)
	}
	if len(repo.deletedPoints) != 1 || repo.deletedPoints[0] != "s-old" {
		t.Fatalf("o'chirilgan nuqtalar: %v", repo.deletedPoints)
	}
}

// Asosiy vektor bu yo'l bilan o'chmaydi — 409.
func TestDeleteSampleRefusesMain(t *testing.T) {
	repo := galleryRepo()
	err := NewDirectory(repo).DeleteSample(context.Background(), "P1", "main")
	if domain.CodeOf(err) != domain.CodeMainSample {
		t.Fatalf("kod %v, kutilgan main_sample", domain.CodeOf(err))
	}
	if len(repo.deletedPoints) != 0 {
		t.Fatal("asosiy vektor o'chirildi")
	}
}

// Boshqa shaxsning namunasi idsi bilan begona galereyaga tegib bo'lmaydi.
func TestDeleteSampleOfAnotherPersonIsNotFound(t *testing.T) {
	repo := galleryRepo()
	err := NewDirectory(repo).DeleteSample(context.Background(), "P2", "s-old")
	if domain.CodeOf(err) != domain.CodeNotFound {
		t.Fatalf("kod %v, kutilgan not_found", domain.CodeOf(err))
	}
	if len(repo.deletedPoints) != 0 {
		t.Fatal("begona namuna o'chirildi")
	}
}

// person_ids qidiruvga yetib borishi kerak (1:N va nomzodlar).
func TestVerifyAndSearchPassPersonIDs(t *testing.T) {
	repo := searchRepo(domain.Match{Person: domain.Person{ID: "P1"}, Score: 0.9})
	analyzer := &fakeAnalyzer{face: liveFace(), liveness: &domain.Liveness{IsReal: true}}
	v := NewVerifier(analyzer, repo, 0.5, testLogger())
	within := []string{"P1", "P2"}

	if _, err := v.Execute(context.Background(), []byte("f"), within, "req"); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if len(repo.lastWithin) != 2 {
		t.Fatalf("verify: filtr yetib bormadi: %v", repo.lastWithin)
	}

	repo.lastWithin = nil
	if _, err := v.Search(context.Background(), []byte("f"), 5, false, within, "req"); err != nil {
		t.Fatalf("Search: %v", err)
	}
	if len(repo.lastWithin) != 2 {
		t.Fatalf("search: filtr yetib bormadi: %v", repo.lastWithin)
	}
}
