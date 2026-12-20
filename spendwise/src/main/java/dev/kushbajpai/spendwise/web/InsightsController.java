package dev.kushbajpai.spendwise.web;

import dev.kushbajpai.spendwise.ai.BudgetInsights;
import dev.kushbajpai.spendwise.analytics.MonthlySummary;
import dev.kushbajpai.spendwise.analytics.Subscription;
import dev.kushbajpai.spendwise.service.InsightsService;
import java.time.YearMonth;
import java.util.List;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api")
public class InsightsController {

    private final InsightsService insights;

    public InsightsController(InsightsService insights) {
        this.insights = insights;
    }

    @GetMapping("/summary")
    public MonthlySummary summary(@RequestParam(required = false) YearMonth month) {
        return insights.summary(month == null ? insights.currentMonth() : month);
    }

    @GetMapping("/subscriptions")
    public List<Subscription> subscriptions() {
        return insights.subscriptions();
    }

    @GetMapping("/insights")
    public BudgetInsights advice(@RequestParam(required = false) YearMonth month) {
        return insights.insights(month == null ? insights.currentMonth() : month);
    }
}
