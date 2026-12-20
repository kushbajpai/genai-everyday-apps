package dev.kushbajpai.spendwise;

import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.MerchantNormalizer;
import dev.kushbajpai.spendwise.domain.Transaction;
import dev.kushbajpai.spendwise.domain.TransactionType;
import java.math.BigDecimal;
import java.time.LocalDate;

public final class TestData {

    private TestData() {}

    public static Transaction debit(String date, String merchant, String amount, Category category) {
        return tx(date, merchant, amount, category, TransactionType.DEBIT, "USD");
    }

    public static Transaction tx(
            String date, String merchant, String amount, Category category, TransactionType type, String currency) {
        return new Transaction(LocalDate.parse(date), merchant, MerchantNormalizer.key(merchant),
                new BigDecimal(amount), currency, category, type, date + merchant + amount);
    }
}
