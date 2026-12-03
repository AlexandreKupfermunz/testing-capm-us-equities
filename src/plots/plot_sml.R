# Security market line: individual stocks and beta-sorted portfolios.
# Run from the repo root: Rscript src/plots/plot_sml.R

library(ggplot2)

read_table <- function(name) {
  read.csv(file.path("results", "tables", name))
}

premium_of <- function(table, model_name) {
  row <- table[table$model == model_name & table$term == "beta", ]
  12 * row$capm_value
}

stocks <- read_table("betas_full_period.csv")
portfolios <- read_table("portfolio_betas.csv")
premium_full <- premium_of(read_table("cross_section_naive.csv"), "naive_beta")
premium_late <- premium_of(read_table("cross_section_portfolios.csv"), "portfolios_2005_beta")

label_stocks <- "89 stocks, 2000-2024"
label_portfolios <- "10 beta-sorted portfolios, 2005-2024"

points <- rbind(
  data.frame(beta = stocks$beta, ret = 12 * stocks$mean_excess_ret, panel = label_stocks),
  data.frame(beta = portfolios$beta, ret = 12 * portfolios$mean_excess_ret, panel = label_portfolios)
)
capm <- data.frame(panel = c(label_stocks, label_portfolios),
                   intercept = c(0, 0), slope = c(premium_full, premium_late),
                   line = "CAPM prediction")

fitted_line <- function(panel_name) {
  data <- points[points$panel == panel_name, ]
  model <- lm(ret ~ beta, data = data)
  data.frame(panel = panel_name, intercept = coef(model)[1], slope = coef(model)[2],
             line = "Estimated line")
}
lines <- rbind(capm, fitted_line(label_stocks), fitted_line(label_portfolios))

panel_order <- c(label_stocks, label_portfolios)
points$panel <- factor(points$panel, levels = panel_order)
lines$panel <- factor(lines$panel, levels = panel_order)

plot <- ggplot(points, aes(x = beta, y = ret)) +
  geom_hline(yintercept = 0, colour = "grey80") +
  geom_point(colour = "grey40", alpha = 0.75, size = 2) +
  geom_abline(data = lines, aes(intercept = intercept, slope = slope,
                                colour = line, linetype = line), linewidth = 0.9) +
  facet_wrap(~ panel) +
  scale_colour_manual(values = c("CAPM prediction" = "grey45", "Estimated line" = "black")) +
  scale_linetype_manual(values = c("CAPM prediction" = "dashed", "Estimated line" = "solid")) +
  scale_y_continuous(labels = function(x) paste0(round(100 * x), "%")) +
  labs(x = "Beta", y = "Mean excess return (annualised)", colour = NULL, linetype = NULL) +
  theme_bw(base_size = 12) +
  theme(legend.position = "bottom")

dir.create(file.path("results", "figures"), showWarnings = FALSE, recursive = TRUE)
ggsave(file.path("results", "figures", "sml.png"), plot, width = 9, height = 4.5, dpi = 200, bg = "white")
