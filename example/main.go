package main

import (
	"context"
	"log"
	"os"
	"time"

	"github.com/jairjosafath/adk/models/ollama"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

const defaultModel = "qwen3:1.7b"

type timeOutput struct {
	Time string `json:"time"`
}

// getWeather is a stand-in for a real weather API so the sample runs offline
// once the model call returns. It shows a plain Go function surfaced to an
// OpenAI model as a tool via ADK's function-calling support.
func getCurrentTime(_ agent.Context, _ struct{}) (timeOutput, error) {
	return timeOutput{
		Time: time.Now().Format(time.RFC1123),
	}, nil
}

func main() {
	ctx := context.Background()

	// Point at api.openai.com with a key, or at any endpoint that implements the
	// OpenAI Responses API (recent Ollama, LM Studio, vLLM) via OPENAI_BASE_URL.
	model, err := ollama.NewModel(defaultModel, &ollama.Config{})
	if err != nil {
		log.Fatalf("Failed to create model: %v", err)
	}

	timeTool, err := functiontool.New(functiontool.Config{
		Name:        "get_time",
		Description: "Returns the current time.",
	}, getCurrentTime)
	if err != nil {
		log.Fatalf("Failed to create tool: %v", err)
	}

	a, err := llmagent.New(llmagent.Config{
		Name:        "time_agent",
		Model:       model,
		Description: "Answers what the time is.",
		Instruction: "You are a helpful assistant. When asked about the time, call the get_time tool and report the result.",
		Tools: []tool.Tool{
			timeTool,
		},
	})
	if err != nil {
		log.Fatalf("Failed to create agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader: agent.NewSingleLoader(a),
	}

	l := full.NewLauncher()
	if err = l.Execute(ctx, config, os.Args[1:]); err != nil {
		log.Fatalf("Run failed: %v\n\n%s", err, l.CommandLineSyntax())
	}
}
