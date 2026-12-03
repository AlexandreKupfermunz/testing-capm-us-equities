# Mean-variance diagram, diversification curve and out-of-sample wealth.
# Run from the repo root: Rscript src/plots/plot_portfolios.R

library(ggplot2)

read_table <- function(name) {
  read.csv(file.path("results", "tables", name), check.names = FALSE)
}

percent <- function(x) paste0(round(100 * x), "%")

save_plot <- function(plot, name, width, height) {
  ggsave(file.path("results", "figures", name), plot, width = width, height = height,
         dpi = 200, bg = "white")
}

dir.create(file.path("results", "figures"), showWarnings = FALSE, recursive = TRUE)

# 1. Mean-variance diagram
assets <- read_table("mv_assets.csv")
frontier <- read_table("mv_frontier.csv")
points <- read_table("mv_portfolios.csv")
tangency <- points[points$portfolio == "Tangency", ]

# Zoom on the useful area. Each portfolio has a boxed label with its Sharpe ratio.
x_max <- 0.35
n_hidden <- sum(assets$vol > x_max | assets$mean < -0.01)
market <- points[points$portfolio == "Market", ]

# Position of each label (lx, ly), linked to its point by a thin line.
labels <- data.frame(
  portfolio = c("Tangency", "Tangency long only", "GMV", "GMV long only", "Market", "1/N"),
  lx = c(0.225, 0.220, 0.045, 0.050, 0.130, 0.235),
  ly = c(0.265, 0.205, 0.130, 0.055, 0.015, 0.035)
)
labels <- merge(labels, points, by = "portfolio")
labels$text <- paste0(labels$portfolio, "\nSharpe ", sprintf("%.2f", labels$sharpe))

# Only the efficient (upper) half of each frontier is drawn.
gmv <- points[points$portfolio == "GMV", ]
efficient <- frontier[frontier$type == "No short sales" | frontier$mean >= gmv$mean, ]

mv <- ggplot() +
  geom_point(data = assets, aes(vol, mean), colour = "grey75", size = 1.8) +
  annotate("segment", x = 0, y = 0, xend = x_max, yend = x_max * market$sharpe,
           colour = "grey45", linetype = "dotted", linewidth = 0.7) +
  geom_path(data = efficient, aes(vol, mean, linetype = type), linewidth = 0.9) +
  geom_segment(data = labels, aes(x = vol, y = mean, xend = lx, yend = ly),
               colour = "grey40", linewidth = 0.3) +
  geom_point(data = points, aes(vol, mean), size = 3) +
  geom_label(data = labels, aes(lx, ly, label = text), size = 3.2, lineheight = 0.95,
             fill = "white") +
  annotate("text", x = x_max, y = x_max * market$sharpe + 0.012, hjust = 1, size = 3.2,
           colour = "grey30", label = "Passive: risk-free + market") +
  scale_linetype_manual(values = c("No short sales" = "solid", "Short sales allowed" = "dashed")) +
  coord_cartesian(xlim = c(0, x_max), ylim = c(-0.01, 0.30)) +
  scale_x_continuous(labels = percent, breaks = seq(0, x_max, 0.05)) +
  scale_y_continuous(labels = percent, breaks = seq(0, 0.30, 0.05)) +
  labs(x = "Volatility (annualised)", y = "Mean excess return (annualised)",
       linetype = "Efficient frontier",
       caption = paste0("58 firms with full history, 2000-2024, in sample. Grey dots: stocks (",
                        n_hidden, " outside the frame).")) +
  theme_bw(base_size = 12) +
  theme(legend.position = "bottom", legend.key.width = grid::unit(1.4, "cm"),
        panel.grid.minor = element_blank())
save_plot(mv, "mean_variance.png", 9, 6)

# 2. Diversification
curve <- read_table("diversification.csv")
div <- ggplot(curve, aes(n_stocks, mean_vol)) +
  geom_line(colour = "black", linewidth = 1) +
  geom_hline(aes(yintercept = market_vol), linetype = "dashed") +
  annotate("text", x = max(curve$n_stocks), y = curve$market_vol[1] - 0.007,
           label = "Market", hjust = 1) +
  scale_y_continuous(labels = percent) +
  labs(x = "Number of stocks (equal weights)", y = "Average volatility (annualised)") +
  theme_bw(base_size = 12)
save_plot(div, "diversification.png", 7, 4)

# 3. Out-of-sample cumulative wealth
returns <- read_table("oos_returns.csv")
# One panel per strategy, each compared with the market (only two legend entries).
strategies <- c("1/N", "GMV Ledoit-Wolf", "GMV long only", "Tangency sample",
                "Tangency Ledoit-Wolf", "Tangency long only")
dates <- as.Date(paste0(returns$yyyymm, "01"), format = "%Y%m%d")
wealth <- data.frame()
for (name in strategies) {
  wealth <- rbind(wealth,
    data.frame(date = dates, panel = name, series = "Strategy",
               value = cumprod(1 + returns[[name]])),
    data.frame(date = dates, panel = name, series = "Market",
               value = cumprod(1 + returns[["Market"]])))
}
wealth$panel <- factor(wealth$panel, levels = strategies)
oos <- ggplot(wealth, aes(date, value, colour = series, linewidth = series)) +
  geom_line() +
  facet_wrap(~ panel, ncol = 3) +
  scale_colour_manual(values = c("Strategy" = "black", "Market" = "grey60")) +
  scale_linewidth_manual(values = c("Strategy" = 0.6, "Market" = 0.6)) +
  scale_y_log10() +
  scale_x_date(breaks = as.Date(c("2012-01-01", "2016-01-01", "2020-01-01", "2024-01-01")),
               date_labels = "%Y") +
  labs(x = NULL, y = "Cumulative excess wealth (log scale)", colour = NULL, linewidth = NULL,
       caption = "Out of sample, 2010-2024, 10-year estimation window, annual rebalancing, no costs.") +
  theme_bw(base_size = 12) +
  theme(legend.position = "bottom")
save_plot(oos, "oos_wealth.png", 9, 5.5)
