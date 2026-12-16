package httpapi

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/face_detecting_microservice/golang-backend/internal/domain"
	"github.com/face_detecting_microservice/golang-backend/internal/usecase"
)

func formContext(t *testing.T, form url.Values) (*gin.Context, *httptest.ResponseRecorder) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest(http.MethodPost, "/", strings.NewReader(form.Encode()))
	c.Request.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	return c, w
}

func TestPersonIDsOfAcceptsRepeatedAndCommaSeparated(t *testing.T) {
	c, _ := formContext(t, url.Values{
		"person_ids":   {"A, B", "C"},
		"person_ids[]": {"B", " D "},
	})
	got, ok := personIDsOf(c)
	if !ok {
		t.Fatal("rad etildi")
	}
	if strings.Join(got, "|") != "A|B|C|D" {
		t.Fatalf("got %v", got)
	}
}

func TestPersonIDsOfEmptyMeansWholeBase(t *testing.T) {
	c, _ := formContext(t, url.Values{})
	got, ok := personIDsOf(c)
	if !ok || len(got) != 0 {
		t.Fatalf("got %v ok=%v", got, ok)
	}
}

func TestPersonIDsOfRejectsTooMany(t *testing.T) {
	ids := make([]string, maxPersonIDs+1)
	for i := range ids {
		ids[i] = strconv.Itoa(i)
	}
	c, w := formContext(t, url.Values{"person_ids": {strings.Join(ids, ",")}})
	if _, ok := personIDsOf(c); ok {
		t.Fatal("chegaradan oshgan ro'yxat qabul qilindi")
	}
	if w.Code != http.StatusBadRequest {
		t.Fatalf("status %d", w.Code)
	}
}

type sampleRepo struct {
	domain.PersonRepository
	deleted []string
}

func (r *sampleRepo) Samples(context.Context, string) ([]domain.Sample, error) {
	return []domain.Sample{{ID: "main", Main: true}, {ID: "g1"}}, nil
}

func (r *sampleRepo) DeletePoint(_ context.Context, id string) error {
	r.deleted = append(r.deleted, id)
	return nil
}

type nopAudit struct{}

func (nopAudit) Record(domain.AuditEntry) {}

// Asosiy vektor — 409, galereya namunasi — 200.
func TestDeleteSampleHTTPStatus(t *testing.T) {
	gin.SetMode(gin.TestMode)
	repo := &sampleRepo{}
	h := NewPersonHandler(nil, nil, nil, nil, usecase.NewDirectory(repo), nil, nopAudit{}, nil, 1<<20)
	r := gin.New()
	r.DELETE("/persons/:person_id/samples/:sample_id", h.DeleteSample)

	for id, want := range map[string]int{"main": http.StatusConflict, "g1": http.StatusOK, "x": http.StatusNotFound} {
		w := httptest.NewRecorder()
		r.ServeHTTP(w, httptest.NewRequest(http.MethodDelete, "/persons/P/samples/"+id, nil))
		if w.Code != want {
			t.Errorf("%s: status %d, kutilgan %d (%s)", id, w.Code, want, w.Body)
		}
	}
	if len(repo.deleted) != 1 || repo.deleted[0] != "g1" {
		t.Fatalf("o'chirilganlar: %v", repo.deleted)
	}
}
