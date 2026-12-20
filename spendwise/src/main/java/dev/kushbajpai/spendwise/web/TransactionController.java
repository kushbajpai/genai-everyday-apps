package dev.kushbajpai.spendwise.web;

import dev.kushbajpai.spendwise.domain.Category;
import dev.kushbajpai.spendwise.domain.Transaction;
import dev.kushbajpai.spendwise.domain.TransactionRepository;
import dev.kushbajpai.spendwise.service.ImportResult;
import dev.kushbajpai.spendwise.service.ImportService;
import dev.kushbajpai.spendwise.service.InsightsService;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import java.io.IOException;
import java.time.YearMonth;
import java.util.List;
import java.util.NoSuchElementException;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

@RestController
@RequestMapping("/api")
public class TransactionController {

    public record TextImport(@NotBlank String text) {}

    public record CategoryUpdate(@NotNull Category category) {}

    private final ImportService importService;
    private final InsightsService insights;
    private final TransactionRepository repository;

    public TransactionController(
            ImportService importService, InsightsService insights, TransactionRepository repository) {
        this.importService = importService;
        this.insights = insights;
        this.repository = repository;
    }

    @PostMapping("/import/text")
    public ImportResult importText(@Valid @RequestBody TextImport body) {
        return importService.importText(body.text());
    }

    @PostMapping("/import/receipt")
    public ImportResult importReceipt(@RequestParam("file") MultipartFile file) throws IOException {
        return importService.importReceipt(file.getBytes(), file.getContentType());
    }

    @GetMapping("/transactions")
    public List<Transaction> list(@RequestParam(required = false) YearMonth month) {
        YearMonth m = month == null ? insights.currentMonth() : month;
        return repository.findByDateBetweenOrderByDateDescIdDesc(m.atDay(1), m.atEndOfMonth());
    }

    /** Users can correct a category the model got wrong. */
    @PatchMapping("/transactions/{id}")
    public Transaction recategorize(@PathVariable long id, @Valid @RequestBody CategoryUpdate body) {
        Transaction t = repository.findById(id).orElseThrow(() -> new NoSuchElementException("No transaction " + id));
        t.setCategory(body.category());
        return repository.save(t);
    }

    @DeleteMapping("/transactions/{id}")
    @ResponseStatus(HttpStatus.NO_CONTENT)
    public void delete(@PathVariable long id) {
        if (!repository.existsById(id)) throw new NoSuchElementException("No transaction " + id);
        repository.deleteById(id);
    }
}
