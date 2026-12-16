package usecase

import (
	"context"
	"sort"

	"github.com/face_detecting_microservice/golang-backend/internal/domain"
)

// Directory — ro'yxatdan o'tganlar ustidagi CRUD stsenariylari.
type Directory struct {
	repo domain.PersonRepository
}

func NewDirectory(repo domain.PersonRepository) *Directory {
	return &Directory{repo: repo}
}

func (d *Directory) Get(ctx context.Context, personID string) (*domain.Person, error) {
	if personID == "" {
		return nil, domain.NewError(domain.CodeInvalidInput, "`person_id` majburiy.")
	}

	person, err := d.repo.Get(ctx, personID)
	if err != nil {
		return nil, err
	}
	if person == nil {
		return nil, domain.NewError(domain.CodePersonNotFound,
			"Bunday person_id bilan inson topilmadi.").
			WithDetails(map[string]any{"person_id": personID})
	}
	return person, nil
}

func (d *Directory) Delete(ctx context.Context, personID string) error {
	// Avval mavjudligini tekshiramiz — aks holda mijoz o'chirilmagan yozuvni
	// o'chirildi deb o'ylaydi (Qdrant yo'q ID uchun ham xato bermaydi).
	if _, err := d.Get(ctx, personID); err != nil {
		return err
	}
	return d.repo.Delete(ctx, personID)
}

// Samples — shaxsning barcha vektorlari: avval asosiysi, keyin galereya
// (yaratilish vaqti bo'yicha).
func (d *Directory) Samples(ctx context.Context, personID string) ([]domain.Sample, error) {
	samples, err := d.repo.Samples(ctx, personID)
	if err != nil {
		return nil, err
	}
	sort.SliceStable(samples, func(i, j int) bool {
		if samples[i].Main != samples[j].Main {
			return samples[i].Main
		}
		return samples[i].CreatedAt.Before(samples[j].CreatedAt)
	})
	return samples, nil
}

// DeleteSample — galereyadagi bitta namunani o'chiradi.
//
// Asosiy vektor bu yo'l bilan o'chirilmaydi (409): u shaxsning tayanch
// yozuvi, uni almashtirish — `register replace=true`, o'chirish — butun
// shaxsni o'chirish. Namuna boshqa shaxsniki bo'lsa "topilmadi" — id
// taxmin qilib begona galereyaga tegib bo'lmasligi uchun.
func (d *Directory) DeleteSample(ctx context.Context, personID, sampleID string) error {
	if personID == "" || sampleID == "" {
		return domain.NewError(domain.CodeInvalidInput, "`person_id` va `sample_id` majburiy.")
	}
	samples, err := d.repo.Samples(ctx, personID)
	if err != nil {
		return err
	}
	for _, s := range samples {
		if s.ID != sampleID {
			continue
		}
		if s.Main {
			return domain.NewError(domain.CodeMainSample,
				"Asosiy vektorni namuna sifatida o'chirib bo'lmaydi.").
				WithDetails(map[string]any{"person_id": personID, "sample_id": sampleID})
		}
		return d.repo.DeletePoint(ctx, sampleID)
	}
	return domain.NewError(domain.CodeNotFound, "Bunday namuna topilmadi.").
		WithDetails(map[string]any{"person_id": personID, "sample_id": sampleID})
}

type PersonPage struct {
	People     []domain.Person `json:"persons"`
	NextOffset string          `json:"next_offset,omitempty"`
}

func (d *Directory) List(ctx context.Context, limit int, offset string) (*PersonPage, error) {
	people, next, err := d.repo.List(ctx, limit, offset)
	if err != nil {
		return nil, err
	}
	return &PersonPage{People: people, NextOffset: next}, nil
}

func (d *Directory) Count(ctx context.Context) (int64, error) {
	return d.repo.Count(ctx)
}
