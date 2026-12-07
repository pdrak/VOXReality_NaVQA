from scipy.stats import pearsonr

#A = [2, 4, 8, 16, 32, 64, 128]
#B = [4, 8, 16, 32, 64, 128, 256]
#A = [2, 12, 22, 32, 42, 52, 62]
#B = [4, 14, 24, 34, 44, 54, 64]
A = [0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14, 16, 16, 18, 18, 20, 20]
B = [2, 0, 4, 2, 6, 4, 8, 6, 10, 8, 12, 10, 14, 12, 16, 14, 18, 16, 20, 18, 22]

for i in range(2, len(A)+1):
    correlation, _ = pearsonr(A[:i], B[:i])
    print(f"i={i} Pearson correlation: {correlation:.2f}")

pass
