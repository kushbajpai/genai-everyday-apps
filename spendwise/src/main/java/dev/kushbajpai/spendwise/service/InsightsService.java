package dev.kushbajpai.spendwise.service;

import dev.kushbajpai.spendwise.ai.BudgetAdvisor;
import dev.kushbajpai.spendwise.ai.BudgetInsights;
import dev.kushbajpai.spendwise.analytics.MonthlySummary;
import dev.kushbajpai.spendwise.analytics.SpendingAnalytics;
import dev.kushbajpai.spendwise.analytics.Subscription;
import dev.kushbajpai.spendwise.analytics.SubscriptionDetector;
import dev.kushbajpai.spendwise.domain.TransactionRepository;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.time.Clock;
import java.time.LocalDate;
import java.time.YearMonth;
import java.util.List;
import org.springframework.stereotype.Service;

@Service
public class InsightsService {

    private final TransactionRepository repository;
    private final SpendingAnalytics analytics;
    private final SubscriptionDetector detector;
    private final BudgetAdvisor advisor;
    private final Clock clock;

    public InsightsService(
            TransactionRepository repository,
            SpendingAnalytics analytics,
            SubscriptionDetector detector,
            BudgetAdvisor advisor,
            Clock clock) {
        this.repository = repository;
        this.analytics = analytics;
        this.detector = detector;
        this.advisor = advisor;
        this.clock = clock;
    }

    public MonthlySummary summary(YearMonth month) {
        YearMonth prev = month.minusMonths(1);
        return analytics.summarize(
                month,
                repository.findByDateBetweenOrderByDateDescIdDesc(month.atDay(1), month.atEndOfMonth()),
                repository.findByDateBetweenOrderByDateDescIdDesc(prev.atDay(1), prev.atEndOfMonth()));
    }

    public List<Subscription> subscriptions() {
        LocalDate today = LocalDate.now(clock);
        return detector.detect(
                repository.findByTypeAndDateAfterOrderByDate(TransactionType.DEBIT, today.minusMonths(13)),
                today);
    }

    public BudgetInsights insights(YearMonth month) {
        MonthlySummary summary = summary(month);
        if (summary.transactionCount() == 0) {
            throw new IllegalArgumentException("No transactions in " + month + " yet. Import some first.");
        }
        return advisor.advise(summary, subscriptions());
    }

    public YearMonth currentMonth() {
        return YearMonth.now(clock);
    }
}
