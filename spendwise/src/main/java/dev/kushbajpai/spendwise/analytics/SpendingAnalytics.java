package dev.kushbajpai.spendwise.analytics;

import dev.kushbajpai.spendwise.analytics.MonthlySummary.CategoryTotal;
import dev.kushbajpai.spendwise.analytics.MonthlySummary.MerchantTotal;
import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.Transaction;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.YearMonth;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import org.springframework.stereotype.Component;

/** Pure aggregation over transactions; deterministic and easy to unit test. */
@Component
public class SpendingAnalytics {

    public MonthlySummary summarize(YearMonth month, List<Transaction> current, List<Transaction> previous) {
        String currency = dominantCurrency(current, previous);
        List<Transaction> cur = inCurrency(current, currency);
        List<Transaction> prev = inCurrency(previous, currency);

        List<Transaction> spend = debits(cur);
        BigDecimal spent = sum(spend);
        BigDecimal prevSpent = sum(debits(prev));
        BigDecimal income = sum(cur.stream().filter(t -> t.getType() == TransactionType.CREDIT).toList());

        Map<Category, BigDecimal> prevByCategory = byCategory(debits(prev));
        List<CategoryTotal> categories = byCategory(spend).entrySet().stream()
                .map(e -> new CategoryTotal(
                        e.getKey(),
                        e.getValue(),
                        percent(e.getValue(), spent),
                        prevByCategory.getOrDefault(e.getKey(), BigDecimal.ZERO)))
                .sorted(Comparator.comparing(CategoryTotal::amount).reversed())
                .toList();

        List<MerchantTotal> merchants = spend.stream()
                .collect(Collectors.groupingBy(Transaction::getMerchantKey))
                .entrySet().stream()
                .map(e -> new MerchantTotal(e.getKey(), sum(e.getValue()), e.getValue().size()))
                .sorted(Comparator.comparing(MerchantTotal::amount).reversed())
                .limit(5)
                .toList();

        Double change = prevSpent.signum() == 0 ? null : percent(spent.subtract(prevSpent), prevSpent);
        return new MonthlySummary(
                month, currency, spent, income, prevSpent, change, cur.size(), categories, merchants);
    }

    private static String dominantCurrency(List<Transaction> current, List<Transaction> previous) {
        List<Transaction> pool = current.isEmpty() ? previous : current;
        return pool.stream()
                .collect(Collectors.groupingBy(Transaction::getCurrency, Collectors.counting()))
                .entrySet().stream()
                .max(Map.Entry.comparingByValue())
                .map(Map.Entry::getKey)
                .orElse("USD");
    }

    private static List<Transaction> inCurrency(List<Transaction> txs, String currency) {
        return txs.stream().filter(t -> t.getCurrency().equals(currency)).toList();
    }

    private static List<Transaction> debits(List<Transaction> txs) {
        return txs.stream().filter(t -> t.getType() == TransactionType.DEBIT).toList();
    }

    private static BigDecimal sum(List<Transaction> txs) {
        return txs.stream().map(Transaction::getAmount).reduce(BigDecimal.ZERO, BigDecimal::add);
    }

    private static Map<Category, BigDecimal> byCategory(List<Transaction> txs) {
        return txs.stream().collect(Collectors.groupingBy(
                Transaction::getCategory,
                Collectors.reducing(BigDecimal.ZERO, Transaction::getAmount, BigDecimal::add)));
    }

    private static double percent(BigDecimal part, BigDecimal whole) {
        if (whole.signum() == 0) return 0;
        return part.multiply(BigDecimal.valueOf(100)).divide(whole, 1, RoundingMode.HALF_UP).doubleValue();
    }
}
