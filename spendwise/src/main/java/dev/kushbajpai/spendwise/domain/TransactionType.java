package dev.kushbajpai.spendwise.domain;

public enum TransactionType {
    /** Money leaving the account. */
    DEBIT,
    /** Money coming in: salary, refunds, transfers received. */
    CREDIT
}
