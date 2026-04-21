class Battery:

    def __init__(self):
        self.capacity = 100
        self.soc = 50
        self.efficiency = 0.95
        self.health = 100  

    def charge(self, amount):

        charged = min(amount * self.efficiency, self.capacity - self.soc)

        self.soc += charged

        self.health -= charged * 0.002

        return charged


    def discharge(self, amount):

        discharged = min(amount / self.efficiency, self.soc)

        self.soc -= discharged

        self.health -= discharged * 0.002

        return discharged