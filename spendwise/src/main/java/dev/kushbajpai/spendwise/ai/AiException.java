package dev.kushbajpai.spendwise.ai;

/** A failure talking to the model. The message is safe to show to end users. */
public class AiException extends RuntimeException {

    private final boolean retryable;

    public AiException(String message, boolean retryable, Throwable cause) {
        super(message, cause);
        this.retryable = retryable;
    }

    public boolean isRetryable() {
        return retryable;
    }
}
