sns.scatterplot(x='income', y='spending', hue='Cluster', data=data, palette='tab10')
plt.title('Customer Segments based on Income and Spending')
plt.show()