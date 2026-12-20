package dev.kushbajpai.spendwise.ai;

import dev.kushbajpai.spendwise.analytics.MonthlySummary;
import dev.kushbajpai.spendwise.analytics.Subscription;
import java.util.List;

/** Port for personalised budgeting advice. Receives aggregates only, never raw transactions. */
public interface BudgetAdvisor {

    BudgetInsights advise(MonthlySummary summary, List<Subscription> subscriptions);
}
