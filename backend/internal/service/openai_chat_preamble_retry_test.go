package service

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/Wei-Shaw/sub2api/internal/config"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

func TestChatPreambleKeepaliveDoesNotCommitBeforeRetry(t *testing.T) {
	reader, writer := io.Pipe()
	defer func() { _ = reader.Close() }()
	done := make(chan struct{})
	go func() {
		defer close(done)
		defer func() { _ = writer.Close() }()
		_, _ = io.WriteString(writer, "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n")
		time.Sleep(1200 * time.Millisecond)
		_, _ = io.WriteString(writer, "data: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"code\":\"server_is_overloaded\",\"message\":\"Our servers are currently overloaded. Please try again later.\"}}}\n\n")
	}()
	t.Cleanup(func() { _ = reader.Close(); <-done })
	rec := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(rec)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	cfg := &config.Config{}
	cfg.Gateway.StreamKeepaliveInterval = 1
	svc := &OpenAIGatewayService{cfg: cfg}
	result, err := svc.handleChatStreamingResponse(
		&http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader},
		c, &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth},
		"gpt-6-astra", "gpt-6-astra", "gpt-6-astra", time.Now(), 100,
	)
	var failover *UpstreamFailoverError
	require.True(t, errors.As(err, &failover))
	require.True(t, failover.RetryableOnSameAccount)
	require.Nil(t, result)
	require.False(t, c.Writer.Written(), "a keepalive must not commit the pending role-only preamble")
	require.Empty(t, rec.Body.String())
}

func TestChatPreambleHoldIsBounded(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		reader, writer := io.Pipe()
		defer func() { _ = reader.Close() }()
		defer func() { _ = writer.Close() }()
		rec := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(rec)
		c.Request = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		svc := &OpenAIGatewayService{cfg: &config.Config{}}
		done := make(chan error, 1)
		go func() {
			_, err := svc.handleChatStreamingResponse(
				&http.Response{StatusCode: 200, Header: http.Header{"Content-Type": []string{"text/event-stream"}}, Body: reader},
				c, &Account{ID: 1, Platform: PlatformOpenAI, Type: AccountTypeOAuth},
				"gpt-6-astra", "gpt-6-astra", "gpt-6-astra", time.Now(), 100,
			)
			done <- err
		}()

		_, err := io.WriteString(writer, "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n")
		require.NoError(t, err)
		time.Sleep(4 * time.Second)
		synctest.Wait()
		require.Empty(t, rec.Body.String())

		time.Sleep(time.Second)
		synctest.Wait()
		require.True(t, rec.Flushed)
		require.Contains(t, rec.Body.String(), `"role":"assistant"`)

		_, err = io.WriteString(writer, "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":2,\"output_tokens\":1}}}\n\n")
		require.NoError(t, err)
		require.NoError(t, <-done)
		require.Equal(t, 1, strings.Count(rec.Body.String(), `"role":"assistant"`))
		require.Equal(t, 1, strings.Count(rec.Body.String(), "data: [DONE]"))
	})
}
