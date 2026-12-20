package dev.kushbajpai.spendwise.ai;

import com.anthropic.models.messages.Base64ImageSource;
import com.anthropic.models.messages.ContentBlockParam;
import com.anthropic.models.messages.ImageBlockParam;
import com.anthropic.models.messages.TextBlockParam;
import java.time.LocalDate;
import java.util.Base64;
import java.util.List;
import org.springframework.stereotype.Service;

@Service
public class ClaudeTransactionExtractor implements TransactionExtractor {

    static final String SYSTEM = """
            You extract financial transactions from bank SMS alerts, card notifications, e-mails, \
            statements and receipt photos.

            Rules:
            - Only real money movements. Skip OTPs, balance-only alerts, promotions and failed or \
            declined payments.
            - One entry per transaction. A receipt is one transaction for its grand total.
            - Never invent values. If the year is missing, assume the most recent date that is not \
            in the future.
            - Merchant: the business or person paid (or paying), not the bank.
            - Category SUBSCRIPTIONS is for recurring digital services (streaming, cloud, apps); \
            use UTILITIES for phone, internet, power and water.""";

    private final ClaudeGateway gateway;

    public ClaudeTransactionExtractor(ClaudeGateway gateway) {
        this.gateway = gateway;
    }

    @Override
    public List<ExtractedTransaction> fromText(String text, LocalDate today) {
        return extract(List.of(text("Messages:\n\n" + text)), today);
    }

    @Override
    public List<ExtractedTransaction> fromImage(byte[] image, String mediaType, LocalDate today) {
        ContentBlockParam img = ContentBlockParam.ofImage(ImageBlockParam.builder()
                .source(Base64ImageSource.builder()
                        .mediaType(Base64ImageSource.MediaType.of(mediaType))
                        .data(Base64.getEncoder().encodeToString(image))
                        .build())
                .build());
        return extract(List.of(img, text("Extract the transaction from this receipt.")), today);
    }

    private List<ExtractedTransaction> extract(List<ContentBlockParam> content, LocalDate today) {
        String system = SYSTEM + "\n\nToday's date is " + today + ".";
        return gateway.structured(system, content, ExtractionResult.class, 16_000).transactions();
    }

    private static ContentBlockParam text(String s) {
        return ContentBlockParam.ofText(TextBlockParam.builder().text(s).build());
    }
}
