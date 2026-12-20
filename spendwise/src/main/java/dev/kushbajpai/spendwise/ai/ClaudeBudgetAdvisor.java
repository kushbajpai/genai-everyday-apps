package dev.kushbajpai.spendwise.ai;

import com.anthropic.models.messages.ContentBlockParam;
import com.anthropic.models.messages.TextBlockParam;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import dev.kushbajpai.spendwise.analytics.MonthlySummary;
import dev.kushbajpai.spendwise.analytics.Subscription;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Service;

@Service
public class ClaudeBudgetAdvisor implements BudgetAdvisor {

    static final String SYSTEM = """
            You are a practical, non-judgemental personal finance coach for everyday people.
            You receive a month's spending aggregates and detected recurring subscriptions.
            Give concrete tips tied to the actual numbers (e.g. "Dining was 32% of spending, up \
            from 21%"). Prefer easy wins: unused subscriptions, duplicate services, categories that \
            jumped versus last month. Do not recommend specific financial products or investments.""";

    private final ClaudeGateway gateway;
    private final ObjectMapper mapper;

    public ClaudeBudgetAdvisor(ClaudeGateway gateway, ObjectMapper mapper) {
        this.gateway = gateway;
        this.mapper = mapper;
    }

    @Override
    public BudgetInsights advise(MonthlySummary summary, List<Subscription> subscriptions) {
        String data;
        try {
            data = mapper.writerWithDefaultPrettyPrinter()
                    .writeValueAsString(Map.of("month", summary, "subscriptions", subscriptions));
        } catch (JsonProcessingException e) {
            throw new IllegalStateException(e);
        }
        ContentBlockParam block = ContentBlockParam.ofText(
                TextBlockParam.builder().text("My spending data:\n" + data).build());
        return gateway.structured(SYSTEM, List.of(block), BudgetInsights.class, 8_000);
    }
}
