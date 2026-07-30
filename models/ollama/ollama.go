// Package ollama implements the [model.LLM] interface backed by a local
// Ollama server (https://ollama.com), using its native /api/chat endpoint.
package ollama

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"net/http"
	"os"
	"strings"

	"google.golang.org/adk/v2/model"
	"google.golang.org/genai"
)

const defaultBaseURL = "http://localhost:11434"

// Config holds optional settings for the Ollama model.
type Config struct {
	// BaseURL of the Ollama server.
	// Defaults to $OLLAMA_HOST, then "http://localhost:11434".
	BaseURL string
	// HTTPClient used for requests. Defaults to http.DefaultClient.
	HTTPClient *http.Client
	// KeepAlive controls how long the model stays loaded in memory after the
	// request (e.g. "10m", "-1" for forever). Empty uses the server default.
	KeepAlive string
	// Think enables or disables thinking for reasoning models (e.g. qwen3).
	// Leave nil for the server default; only set it for models that support
	// thinking, as Ollama rejects the option otherwise.
	Think *bool
}

type ollamaModel struct {
	name      string
	baseURL   string
	client    *http.Client
	keepAlive string
	think     *bool
}

// NewModel returns a [model.LLM] backed by an Ollama server.
// The modelName is an Ollama model tag, e.g. "llama3.2:3b".
// cfg may be nil, in which case defaults are used.
func NewModel(modelName string, cfg *Config) (model.LLM, error) {
	if modelName == "" {
		return nil, fmt.Errorf("ollama: model name is required")
	}
	if cfg == nil {
		cfg = &Config{}
	}
	baseURL := cfg.BaseURL
	if baseURL == "" {
		baseURL = os.Getenv("OLLAMA_HOST")
	}
	if baseURL == "" {
		baseURL = defaultBaseURL
	}
	// OLLAMA_HOST is often set without a scheme (e.g. "127.0.0.1:11434").
	if !strings.Contains(baseURL, "://") {
		baseURL = "http://" + baseURL
	}
	client := cfg.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	return &ollamaModel{
		name:      modelName,
		baseURL:   strings.TrimRight(baseURL, "/"),
		client:    client,
		keepAlive: cfg.KeepAlive,
		think:     cfg.Think,
	}, nil
}

func (m *ollamaModel) Name() string {
	return m.name
}

// GenerateContent calls the Ollama /api/chat endpoint.
func (m *ollamaModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		httpResp, err := m.post(ctx, m.chatRequest(req, stream))
		if err != nil {
			yield(nil, err)
			return
		}
		defer httpResp.Body.Close()

		if httpResp.StatusCode != http.StatusOK {
			msg, _ := io.ReadAll(httpResp.Body)
			yield(nil, fmt.Errorf("ollama: %s: %s", httpResp.Status, bytes.TrimSpace(msg)))
			return
		}

		if stream {
			streamResponses(httpResp.Body, yield)
			return
		}

		var resp chatResponse
		if err := json.NewDecoder(httpResp.Body).Decode(&resp); err != nil {
			yield(nil, fmt.Errorf("ollama: decoding response: %w", err))
			return
		}
		if resp.Error != "" {
			yield(nil, fmt.Errorf("ollama: %s", resp.Error))
			return
		}
		yield(toLLMResponse(&resp), nil)
	}
}

// streamResponses reads newline-delimited JSON chunks, yielding each chunk as
// a partial response and a final aggregated response when done. Mirroring the
// ADK streaming aggregator, thinking and answer text are kept as separate
// parts, with thinking carrying Thought: true.
func streamResponses(r io.Reader, yield func(*model.LLMResponse, error) bool) {
	dec := json.NewDecoder(r)
	var thinking, text strings.Builder
	var calls []toolCall
	for {
		var chunk chatResponse
		if err := dec.Decode(&chunk); err != nil {
			if err != io.EOF {
				yield(nil, fmt.Errorf("ollama: decoding stream: %w", err))
			}
			return
		}
		if chunk.Error != "" {
			yield(nil, fmt.Errorf("ollama: %s", chunk.Error))
			return
		}
		thinking.WriteString(chunk.Message.Thinking)
		text.WriteString(chunk.Message.Content)
		calls = append(calls, chunk.Message.ToolCalls...)

		if chunk.Done {
			chunk.Message.Thinking = thinking.String()
			chunk.Message.Content = text.String()
			chunk.Message.ToolCalls = calls
			resp := toLLMResponse(&chunk)
			resp.TurnComplete = true
			yield(resp, nil)
			return
		}
		if partial := toLLMResponse(&chunk); len(partial.Content.Parts) > 0 {
			partial.Partial = true
			if !yield(partial, nil) {
				return
			}
		}
	}
}

func (m *ollamaModel) post(ctx context.Context, chatReq *chatRequest) (*http.Response, error) {
	body, err := json.Marshal(chatReq)
	if err != nil {
		return nil, fmt.Errorf("ollama: encoding request: %w", err)
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, m.baseURL+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := m.client.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("ollama: calling %s: %w", m.baseURL, err)
	}
	return resp, nil
}

// --- request conversion: ADK/genai -> Ollama wire format ---

type chatRequest struct {
	Model     string         `json:"model"`
	Messages  []chatMessage  `json:"messages"`
	Tools     []chatTool     `json:"tools,omitempty"`
	Format    any            `json:"format,omitempty"`
	Options   map[string]any `json:"options,omitempty"`
	Stream    bool           `json:"stream"`
	KeepAlive string         `json:"keep_alive,omitempty"`
	Think     *bool          `json:"think,omitempty"`
}

type chatMessage struct {
	Role      string     `json:"role"`
	Content   string     `json:"content"`
	Thinking  string     `json:"thinking,omitempty"`
	Images    []string   `json:"images,omitempty"`
	ToolCalls []toolCall `json:"tool_calls,omitempty"`
	ToolName  string     `json:"tool_name,omitempty"`
}

type toolCall struct {
	Function toolCallFunction `json:"function"`
}

type toolCallFunction struct {
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

type chatTool struct {
	Type     string           `json:"type"`
	Function chatToolFunction `json:"function"`
}

type chatToolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters,omitempty"`
}

func (m *ollamaModel) chatRequest(req *model.LLMRequest, stream bool) *chatRequest {
	// Prefer req.Model (can be set by callbacks), fall back to the
	// construction-time name.
	name := req.Model
	if name == "" {
		name = m.name
	}
	return &chatRequest{
		Model:     name,
		Messages:  toMessages(req),
		Tools:     toTools(req.Config),
		Format:    toFormat(req.Config),
		Options:   toOptions(req.Config),
		Stream:    stream,
		KeepAlive: m.keepAlive,
		Think:     m.think,
	}
}

func toMessages(req *model.LLMRequest) []chatMessage {
	var msgs []chatMessage
	if req.Config != nil {
		if sys := contentText(req.Config.SystemInstruction); sys != "" {
			msgs = append(msgs, chatMessage{Role: "system", Content: sys})
		}
	}
	for _, c := range req.Contents {
		if c != nil {
			msgs = append(msgs, contentToMessages(c)...)
		}
	}
	return msgs
}

// contentToMessages converts one genai.Content to Ollama messages. Text,
// images and tool calls collapse into a single message; each function
// response becomes its own "tool" role message.
func contentToMessages(c *genai.Content) []chatMessage {
	role := "user"
	if c.Role == genai.RoleModel || c.Role == "assistant" {
		role = "assistant"
	}
	main := chatMessage{Role: role}
	var text strings.Builder
	var toolMsgs []chatMessage
	for _, p := range c.Parts {
		switch {
		case p == nil:
		case p.FunctionCall != nil:
			main.ToolCalls = append(main.ToolCalls, toolCall{Function: toolCallFunction{
				Name:      p.FunctionCall.Name,
				Arguments: p.FunctionCall.Args,
			}})
		case p.FunctionResponse != nil:
			content, _ := json.Marshal(p.FunctionResponse.Response)
			toolMsgs = append(toolMsgs, chatMessage{
				Role:     "tool",
				Content:  string(content),
				ToolName: p.FunctionResponse.Name,
			})
		case p.InlineData != nil:
			main.Images = append(main.Images, base64.StdEncoding.EncodeToString(p.InlineData.Data))
		case p.Text != "" && !p.Thought:
			text.WriteString(p.Text)
		}
	}
	main.Content = text.String()

	var msgs []chatMessage
	if main.Content != "" || len(main.ToolCalls) > 0 || len(main.Images) > 0 {
		msgs = append(msgs, main)
	}
	return append(msgs, toolMsgs...)
}

func contentText(c *genai.Content) string {
	if c == nil {
		return ""
	}
	var sb strings.Builder
	for _, p := range c.Parts {
		if p != nil {
			sb.WriteString(p.Text)
		}
	}
	return sb.String()
}

func toTools(cfg *genai.GenerateContentConfig) []chatTool {
	if cfg == nil {
		return nil
	}
	var tools []chatTool
	for _, t := range cfg.Tools {
		if t == nil {
			continue
		}
		for _, fd := range t.FunctionDeclarations {
			if fd == nil {
				continue
			}
			params := schemaToMap(fd.Parameters)
			if params == nil {
				if js, ok := fd.ParametersJsonSchema.(map[string]any); ok {
					params = js
				}
			}
			tools = append(tools, chatTool{
				Type: "function",
				Function: chatToolFunction{
					Name:        fd.Name,
					Description: fd.Description,
					Parameters:  params,
				},
			})
		}
	}
	return tools
}

// toFormat maps structured-output config to Ollama's "format" field, which
// accepts "json" or a JSON schema object.
func toFormat(cfg *genai.GenerateContentConfig) any {
	if cfg == nil {
		return nil
	}
	if s := schemaToMap(cfg.ResponseSchema); s != nil {
		return s
	}
	if cfg.ResponseMIMEType == "application/json" {
		return "json"
	}
	return nil
}

func toOptions(cfg *genai.GenerateContentConfig) map[string]any {
	if cfg == nil {
		return nil
	}
	opts := map[string]any{}
	if cfg.Temperature != nil {
		opts["temperature"] = *cfg.Temperature
	}
	if cfg.TopP != nil {
		opts["top_p"] = *cfg.TopP
	}
	if cfg.TopK != nil {
		opts["top_k"] = *cfg.TopK
	}
	if cfg.MaxOutputTokens > 0 {
		opts["num_predict"] = cfg.MaxOutputTokens
	}
	if cfg.Seed != nil {
		opts["seed"] = *cfg.Seed
	}
	if len(cfg.StopSequences) > 0 {
		opts["stop"] = cfg.StopSequences
	}
	if len(opts) == 0 {
		return nil
	}
	return opts
}

// schemaToMap converts a genai.Schema to a plain JSON schema map. genai uses
// uppercase type names ("STRING"), JSON schema uses lowercase.
func schemaToMap(s *genai.Schema) map[string]any {
	if s == nil {
		return nil
	}
	m := map[string]any{}
	if s.Type != genai.TypeUnspecified && s.Type != "" {
		m["type"] = strings.ToLower(string(s.Type))
	}
	if s.Description != "" {
		m["description"] = s.Description
	}
	if len(s.Enum) > 0 {
		m["enum"] = s.Enum
	}
	if len(s.Properties) > 0 {
		props := map[string]any{}
		for k, v := range s.Properties {
			props[k] = schemaToMap(v)
		}
		m["properties"] = props
	}
	if len(s.Required) > 0 {
		m["required"] = s.Required
	}
	if s.Items != nil {
		m["items"] = schemaToMap(s.Items)
	}
	if len(m) == 0 {
		return nil
	}
	return m
}

// --- response conversion: Ollama wire format -> ADK/genai ---

type chatResponse struct {
	Model           string      `json:"model"`
	Message         chatMessage `json:"message"`
	Done            bool        `json:"done"`
	DoneReason      string      `json:"done_reason"`
	PromptEvalCount int32       `json:"prompt_eval_count"`
	EvalCount       int32       `json:"eval_count"`
	Error           string      `json:"error"`
}

func toLLMResponse(resp *chatResponse) *model.LLMResponse {
	content := &genai.Content{Role: genai.RoleModel}
	if resp.Message.Thinking != "" {
		content.Parts = append(content.Parts, &genai.Part{Text: resp.Message.Thinking, Thought: true})
	}
	if resp.Message.Content != "" {
		content.Parts = append(content.Parts, &genai.Part{Text: resp.Message.Content})
	}
	for _, tc := range resp.Message.ToolCalls {
		content.Parts = append(content.Parts, &genai.Part{FunctionCall: &genai.FunctionCall{
			Name: tc.Function.Name,
			Args: tc.Function.Arguments,
		}})
	}
	out := &model.LLMResponse{
		Content:      content,
		ModelVersion: resp.Model,
		FinishReason: toFinishReason(resp),
	}
	if resp.PromptEvalCount > 0 || resp.EvalCount > 0 {
		out.UsageMetadata = &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     resp.PromptEvalCount,
			CandidatesTokenCount: resp.EvalCount,
			TotalTokenCount:      resp.PromptEvalCount + resp.EvalCount,
		}
	}
	return out
}

func toFinishReason(resp *chatResponse) genai.FinishReason {
	switch resp.DoneReason {
	case "":
		if resp.Done {
			return genai.FinishReasonStop
		}
		return "" // still streaming
	case "stop":
		return genai.FinishReasonStop
	case "length":
		return genai.FinishReasonMaxTokens
	default:
		return genai.FinishReasonOther
	}
}
