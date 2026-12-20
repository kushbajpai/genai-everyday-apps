package dev.kushbajpai.spendwise.ai;

import static org.assertj.core.api.Assertions.assertThatCode;

import com.anthropic.models.messages.StructuredOutputConfig;
import org.junit.jupiter.api.Test;

/** The SDK validates derived JSON schemas locally; this fails fast if a record uses an unsupported type. */
class SchemaTest {

    @Test
    void outputRecordsProduceValidStructuredOutputSchemas() {
        assertThatCode(() -> StructuredOutputConfig.<ExtractionResult>builder().format(ExtractionResult.class).build())
                .doesNotThrowAnyException();
        assertThatCode(() -> StructuredOutputConfig.<BudgetInsights>builder().format(BudgetInsights.class).build())
                .doesNotThrowAnyException();
    }
}
