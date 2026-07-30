# adk

[![CI](https://github.com/jairjosafath/adk/actions/workflows/ci.yml/badge.svg)](https://github.com/jairjosafath/adk/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/jairjosafath/adk.svg)](https://pkg.go.dev/github.com/jairjosafath/adk)
[![Go Report Card](https://goreportcard.com/badge/github.com/jairjosafath/adk)](https://goreportcard.com/report/github.com/jairjosafath/adk)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Community model implementations for [ADK Go](https://google.github.io/adk-docs/) (`google.golang.org/adk/v2`).

## models/ollama

An implementation of the ADK `model.LLM` interface backed by a local [Ollama](https://ollama.com) server, using its native `/api/chat` endpoint. Supports streaming, tool calling, thinking models, images, and structured output.

### Install

```sh
go get github.com/jairjosafath/adk/models/ollama
```

### Usage

```go
import (
    "github.com/jairjosafath/adk/models/ollama"
    "google.golang.org/adk/v2/agent/llmagent"
)

m, err := ollama.NewModel("llama3.2:3b", nil)
if err != nil {
    // ...
}

agent, err := llmagent.New(llmagent.Config{
    Name:  "my_agent",
    Model: m,
})
```

The server address defaults to `$OLLAMA_HOST`, then `http://localhost:11434`; see `ollama.Config` for other options (base URL, HTTP client, keep-alive, thinking).

### Tests

`go test ./...` runs integration tests against a local Ollama server; they are skipped if no server is reachable. Set `OLLAMA_MODEL` to pick the model used (default `qwen3:1.7b`).

### Run the example

`go run example/main.go web api webui`

## License

[MIT](LICENSE)
