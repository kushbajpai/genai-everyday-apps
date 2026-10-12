package dev.kushbajpai.spendwise.ai;

import com.anthropic.client.AnthropicClient;
import com.anthropic.client.okhttp.AnthropicOkHttpClient;
import com.anthropic.core.JsonValue;
import com.anthropic.errors.AnthropicIoException;
import com.anthropic.errors.AnthropicServiceException;
import com.anthropic.errors.RateLimitException;
import com.anthropic.errors.UnauthorizedException;
import com.anthropic.models.messages.ContentBlockParam;
import com.anthropic.models.messages.OutputConfig;
import com.anthropic.models.messages.StopReason;
import com.anthropic.models.messages.StructuredMessage;
import com.anthropic.models.messages.StructuredMessageCreateParams;
import com.anthropic.models.messages.StructuredOutputConfig;
import java.util.List;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

/**
 * The single place that talks to Claude: structured outputs, effort, refusal fallback and
 * error translation. Everything else in the app depends on the ports, not on the SDK.
 */
@Component
public class ClaudeGateway {

    private static final Logger log = LoggerFactory.getLogger(ClaudeGateway.class);

    private final AiProperties props;
    private volatile AnthropicClient client;

    public ClaudeGateway(AiProperties props) {
        this.props = props;
    }

    /** Created lazily so the app starts (and shows a clear error) without an API key. */
    private AnthropicClient client() {
        AnthropicClient c = client;
        if (c == null) {
            synchronized (this) {
                if (client == null) {
                    try {
                        client = AnthropicOkHttpClient.fromEnv();
                    } catch (RuntimeException e) {
                        throw new AiException("AI is not configured: set ANTHROPIC_API_KEY.", false, e);
                    }
                }
                c = client;
            }
        }
        return c;
    }

    public <T> T structured(String system, List<ContentBlockParam> content, Class<T> type, long maxTokens) {
        StructuredMessageCreateParams.Builder<T> builder = StructuredMessageCreateParams.<T>builder()
                .model(props.model())
                .maxTokens(maxTokens)
                .system(system)
                .outputConfig(StructuredOutputConfig.<T>builder()
                        .effort(OutputConfig.Effort.of(props.effort()))
                        .format(type)
                        .build())
                .addUserMessageOfBlockParams(content);
        if (props.fallbacks()) {
            builder.putAdditionalHeader("anthropic-beta", "server-side-fallback-2026-07-01")
                    .putAdditionalBodyProperty("fallbacks", JsonValue.from("default"));
        }

        StructuredMessage<T> response;
        try {
            response = client().messages().create(builder.build());
        } catch (UnauthorizedException e) {
            throw new AiException("The AI service rejected the API key.", false, e);
        } catch (RateLimitException e) {
            throw new AiException("The AI service is busy. Please retry in a minute.", true, e);
        } catch (AnthropicServiceException e) {
            log.error("Claude API error {}: {}", e.statusCode(), e.getMessage());
            boolean retryable = e.statusCode() >= 500;
            throw new AiException(
                    retryable ? "The AI service is temporarily unavailable." : "The AI request was rejected.",
                    retryable,
                    e);
        } catch (AnthropicIoException e) {
            throw new AiException("Could not reach the AI service.", true, e);
        }

        StopReason stop = response.stopReason().orElse(null);
        if (StopReason.REFUSAL.equals(stop)) {
            throw new AiException("The AI declined to process this input.", false, null);
        }
        if (StopReason.MAX_TOKENS.equals(stop)) {
            throw new AiException("The input is too long. Try importing fewer messages at once.", false, null);
        }
        return response.content().stream()
                .flatMap(block -> block.text().stream())
                .map(text -> text.text())
                .findFirst()
                .orElseThrow(() -> new AiException("The AI returned no result.", true, null));
    }
}
