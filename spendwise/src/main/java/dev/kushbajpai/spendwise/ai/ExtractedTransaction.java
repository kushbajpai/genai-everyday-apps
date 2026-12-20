package dev.kushbajpai.spendwise.ai;

import com.fasterxml.jackson.annotation.JsonPropertyDescription;
import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.TransactionType;

/** One transaction as Claude reads it from an SMS, e-mail, statement or receipt. */
public record ExtractedTransaction(
        @JsonPropertyDescription("Transaction date as YYYY-MM-DD. Use the message date if only that is known.")
                String date,
        @JsonPropertyDescription("Merchant or counterparty name as written, e.g. 'Swiggy', 'NETFLIX.COM'.")
                String merchant,
        @JsonPropertyDescription("Positive amount without currency symbols or thousands separators.")
                double amount,
        @JsonPropertyDescription("ISO 4217 currency code, e.g. INR, USD, EUR.") String currency,
        @JsonPropertyDescription("Best-fit spending category.") Category category,
        @JsonPropertyDescription("DEBIT if money left the account, CREDIT if it came in.")
                TransactionType type) {}
