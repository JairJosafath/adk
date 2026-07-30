package ollama

import (
	"context"
	"net/http"
	"os"
	"testing"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

// newTestModel returns a model backed by a small tool-capable model on the
// local server. Tests keep thinking off unless they exercise it.
func newTestModel(t *testing.T, think bool) model.LLM {
	t.Helper()
	if _, err := http.Get(defaultBaseURL + "/api/tags"); err != nil {
		t.Skipf("no Ollama server at %s: %v", defaultBaseURL, err)
	}
	name := os.Getenv("OLLAMA_MODEL")
	if name == "" {
		name = "qwen3:1.7b"
	}
	m, err := NewModel(name, &Config{Think: &think})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func newTestRequest(prompt string) *model.LLMRequest {
	return &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText(prompt, genai.RoleUser)},
	}
}

func TestGenerateContent(t *testing.T) {
	m := newTestModel(t, false)
	for resp, err := range m.GenerateContent(context.Background(), newTestRequest("Reply with exactly: hello"), false) {
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("response: %+v", resp.Content.Parts[0].Text)
		if resp.Content == nil || len(resp.Content.Parts) == 0 {
			t.Error("empty response content")
		}
	}
}

func TestGenerateContentStream(t *testing.T) {
	m := newTestModel(t, false)
	var partials int
	var final *model.LLMResponse
	for resp, err := range m.GenerateContent(context.Background(), newTestRequest("Count from 1 to 5."), true) {
		if err != nil {
			t.Fatal(err)
		}
		if resp.Partial {
			partials++
		} else {
			final = resp
		}
	}
	if partials == 0 {
		t.Error("expected partial responses")
	}
	if final == nil {
		t.Fatal("expected a final aggregated response")
	}
	if !final.TurnComplete {
		t.Error("final response should have TurnComplete set")
	}
	t.Logf("partials: %d, final: %q", partials, final.Content.Parts[0].Text)
}

// TestGenerateContentStreamThinking verifies that thinking tokens stream as
// partial responses with Thought parts and end up as a Thought part in the
// final aggregated response. Output is capped so the test stays fast.
func TestGenerateContentStreamThinking(t *testing.T) {
	m := newTestModel(t, true)
	req := newTestRequest("What is 2+2?")
	req.Config = &genai.GenerateContentConfig{MaxOutputTokens: 150}

	var thoughtPartials int
	var final *model.LLMResponse
	for resp, err := range m.GenerateContent(context.Background(), req, true) {
		if err != nil {
			t.Fatal(err)
		}
		if resp.Partial {
			for _, p := range resp.Content.Parts {
				if p.Thought {
					thoughtPartials++
				}
			}
		} else {
			final = resp
		}
	}
	if thoughtPartials == 0 {
		t.Error("expected partial responses with Thought parts")
	}
	if final == nil {
		t.Fatal("expected a final aggregated response")
	}
	var thought string
	for _, p := range final.Content.Parts {
		if p.Thought {
			thought = p.Text
		}
	}
	if thought == "" {
		t.Error("expected a Thought part in the final response")
	}
	t.Logf("thought partials: %d, aggregated thought: %.80q...", thoughtPartials, thought)
}

func TestGenerateContentToolCall(t *testing.T) {
	m := newTestModel(t, false)
	req := newTestRequest("What time is it in Amsterdam? Use the get_current_time tool.")
	req.Config = &genai.GenerateContentConfig{
		Tools: []*genai.Tool{{
			FunctionDeclarations: []*genai.FunctionDeclaration{{
				Name:        "get_current_time",
				Description: "Returns the current time in the given city.",
				Parameters: &genai.Schema{
					Type: genai.TypeObject,
					Properties: map[string]*genai.Schema{
						"city": {Type: genai.TypeString, Description: "City name"},
					},
					Required: []string{"city"},
				},
			}},
		}},
	}
	for resp, err := range m.GenerateContent(context.Background(), req, false) {
		if err != nil {
			t.Fatal(err)
		}
		var called bool
		for _, p := range resp.Content.Parts {
			if p.FunctionCall != nil {
				called = true
				t.Logf("tool call: %s(%v)", p.FunctionCall.Name, p.FunctionCall.Args)
			}
		}
		if !called {
			t.Errorf("expected a tool call, got: %+v", resp.Content.Parts)
		}
	}
}
