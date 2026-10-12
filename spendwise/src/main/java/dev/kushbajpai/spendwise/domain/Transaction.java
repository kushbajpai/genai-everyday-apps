package dev.kushbajpai.spendwise.domain;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.Id;
import jakarta.persistence.Index;
import jakarta.persistence.Table;
import java.math.BigDecimal;
import java.time.Instant;
import java.time.LocalDate;

@Entity
@Table(indexes = {@Index(columnList = "date"), @Index(columnList = "fingerprint", unique = true)})
public class Transaction {

    @Id @GeneratedValue private Long id;

    @Column(nullable = false)
    private LocalDate date;

    /** Merchant as written in the source, e.g. "NETFLIX.COM*8273". */
    @Column(nullable = false)
    private String merchant;

    /** Canonical merchant used for grouping, e.g. "NETFLIX". */
    @Column(nullable = false)
    private String merchantKey;

    @Column(nullable = false, precision = 14, scale = 2)
    private BigDecimal amount;

    @Column(nullable = false, length = 3)
    private String currency;

    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private Category category;

    @Enumerated(EnumType.STRING)
    @Column(nullable = false)
    private TransactionType type;

    /** Hash of (date, merchantKey, amount, type) so pasting the same SMS twice is a no-op. */
    @Column(nullable = false, length = 64)
    private String fingerprint;

    @Column(nullable = false)
    private Instant importedAt = Instant.now();

    protected Transaction() {}

    public Transaction(
            LocalDate date,
            String merchant,
            String merchantKey,
            BigDecimal amount,
            String currency,
            Category category,
            TransactionType type,
            String fingerprint) {
        this.date = date;
        this.merchant = merchant;
        this.merchantKey = merchantKey;
        this.amount = amount;
        this.currency = currency;
        this.category = category;
        this.type = type;
        this.fingerprint = fingerprint;
    }

    public Long getId() { return id; }
    public LocalDate getDate() { return date; }
    public String getMerchant() { return merchant; }
    public String getMerchantKey() { return merchantKey; }
    public BigDecimal getAmount() { return amount; }
    public String getCurrency() { return currency; }
    public Category getCategory() { return category; }
    public TransactionType getType() { return type; }
    public String getFingerprint() { return fingerprint; }
    public Instant getImportedAt() { return importedAt; }

    public void setCategory(Category category) { this.category = category; }
}
