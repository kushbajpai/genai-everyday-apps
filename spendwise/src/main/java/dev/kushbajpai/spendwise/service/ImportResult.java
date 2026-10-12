package dev.kushbajpai.spendwise.service;

import dev.kushbajpai.spendwise.domain.Transaction;
import java.util.List;

/**
 * @param imported newly saved transactions
 * @param duplicates already-known transactions that were skipped
 * @param rejected entries the model returned that failed validation
 */
public record ImportResult(List<Transaction> imported, int duplicates, List<String> rejected) {}
